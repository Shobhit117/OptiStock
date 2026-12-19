"""
Numba-accelerated multi-period retail & supply-chain inventory replenishment simulation (`inventory/simulation.py`).

What this module does
---------------------
Evaluates the real-world operational and financial performance of probabilistic demand
forecasts and target-inventory policies over a multi-period horizon:
1. **Target Inventory Resolution (`resolve_target_inventory`)**: Converts DDLT distributions
   into per-period order-up-to targets (`target_inventory`) using either:
   - `policy="quantile"` (service-level quantile `F^{-1}(alpha)` via Numba `O(1)`-memory scan),
   - `policy="newsvendor"` (budget-constrained multi-product newsvendor via Lagrangian bisection),
   - `policy="precomputed"` / `"auto"` (existing `target_inventory` column).
2. **Order-Up-To (Base-Stock) Trajectory Simulation (`_simulate_inventory_trajectory_numba`)**:
   Tracks per-period opening inventory, arriving shipments from in-transit orders, inventory position
   (`on_hand + in_transit - backlog`), periodic replenishment orders every `cycle_time` periods,
   stochastic or deterministic shipment lead times, demand fulfillment, lost sales vs. backorders,
   closing inventory, and period P&L (revenue, purchase spend, holding cost, shortage cost, net profit).
3. **Monte Carlo Lead-Time Simulation (`_simulate_inventory_mc_numba`)**: Simulates `n_sims`
   independent stochastic lead-time trajectories in parallel to quantify confidence intervals
   (`mean`, `std`, `p05`, `p95`) on fill rate, cycle service level, stockout frequency,
   average inventory, and total order volume.
4. **KPI Aggregation (`compute_simulation_kpis`, `InventorySimulationResult`)**: Computes
   overall, per-item, and per-group operational and financial KPIs.

Where it is used
----------------
- Final evaluation stage of `scripts/run_m5_pipeline.py` (Stage 6).
- Exported at top-level package (`InventorySimulator`, `InventorySimulationResult`,
  `simulate_inventory`, `resolve_target_inventory`, `compute_simulation_kpis`).
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
from numba import njit, prange
from numba.typed import List as NumbaList
from scipy.stats import norm

from opti_stock._panel import DenseHistory
from opti_stock.ddlt import (
    _batch_pmf_quantiles_numba,
    _batch_pmf_quantiles_round_numba,
    _pmf_quantile_scalar_numba,
)
from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.newsvendor import (
    _resolve_group_budget,
    _solve_multi_product_newsvendor,
    _solve_multi_product_newsvendor_kings,
)
from opti_stock.inventory.policies import (
    FIFODepletionPolicy,
    NewsvendorPolicy,
    PolicyContext,
    ReplenishmentPolicy,
    ShelfLifeDepletionPolicy,
    coerce_policy,
    coerce_shelf_life_policy,
)
from opti_stock.time_granularity import parse_time_granularity

logger = logging.getLogger(__name__)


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


# Integer mode codes for Numba replenishment & shelf-life kernels:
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


@njit(cache=True)
def _enforce_group_pipeline_budget_numba(
    group_items: np.ndarray,
    g_start: int,
    g_end: int,
    t: int,
    budget_limit: float,
    on_hand_vec: np.ndarray,
    in_transit_vec: np.ndarray,
    inv_pos_f: np.ndarray,
    target_mat: np.ndarray,
    moq_vec: np.ndarray,
    mult_vec: np.ndarray,
    cost_mat: np.ndarray,
    priority_mat: np.ndarray,
    q_desired_f: np.ndarray,
    is_float: bool,
) -> None:
    """
    Enforce the total pipeline inventory budget constraint across items ``group_items[g_start:g_end]``:

        sum_{i in g} cost[i, t] * (on_hand[i] + in_transit[i] + q[i]) <= budget_limit

    while preserving each item's MOQ (``q[i] == 0`` or ``q[i] >= moq[i]``) and case-pack multiple
    (``q[i] in mult[i] * Z_{>= 0}``).
    """
    if math.isinf(budget_limit):
        return

    pipe_before = 0.0
    desired_spend = 0.0
    for p in range(g_start, g_end):
        i = group_items[p]
        c_i = cost_mat[i, t]
        if c_i > 0.0:
            pipe_before += c_i * (float(on_hand_vec[i]) + float(in_transit_vec[i]))
            desired_spend += c_i * q_desired_f[i]

    if pipe_before + desired_spend <= budget_limit + 1e-9:
        return

    rem_budget = budget_limit - pipe_before
    if rem_budget <= 1e-12:
        for p in range(g_start, g_end):
            i = group_items[p]
            if cost_mat[i, t] > 0.0:
                q_desired_f[i] = 0.0
        return

    g_len = g_end - g_start
    q0_buf = np.empty(g_len, dtype=np.float64)
    step_buf = np.empty(g_len, dtype=np.float64)
    min_pos_buf = np.empty(g_len, dtype=np.float64)

    for k in range(g_len):
        i = group_items[g_start + k]
        q0_buf[k] = q_desired_f[i]
        mult_f = float(mult_vec[i])
        moq_f = float(moq_vec[i])
        step_f = mult_f if mult_f > 0.0 else (0.0 if is_float else 1.0)
        step_buf[k] = step_f
        if step_f > 0.0:
            min_pos_buf[k] = (math.ceil(moq_f / step_f - 1e-12) * step_f) if moq_f > 0.0 else step_f
        else:
            min_pos_buf[k] = moq_f

    # Stage 1: 36-step bisection on uniform scale theta in [0, 1] snapped down to legal MOQ/case-pack grid:
    theta_lb = 0.0
    theta_ub = 1.0
    for _ in range(36):
        theta = 0.5 * (theta_lb + theta_ub)
        spend = 0.0
        for k in range(g_len):
            q0 = q0_buf[k]
            i = group_items[g_start + k]
            c_i = cost_mat[i, t]
            if q0 <= 0.0 or c_i <= 0.0:
                continue
            tq = theta * q0
            min_p = min_pos_buf[k]
            step_f = step_buf[k]
            if tq < min_p - 1e-12:
                sq = 0.0
            elif step_f > 0.0:
                sq = math.floor(tq / step_f + 1e-12) * step_f
                if sq < min_p - 1e-12:
                    sq = 0.0
            else:
                sq = tq
            spend += c_i * sq
        if spend <= rem_budget + 1e-9:
            theta_lb = theta
        else:
            theta_ub = theta

    spend_lb = 0.0
    for k in range(g_len):
        q0 = q0_buf[k]
        i = group_items[g_start + k]
        c_i = cost_mat[i, t]
        if q0 <= 0.0 or c_i <= 0.0:
            continue
        tq = theta_lb * q0
        min_p = min_pos_buf[k]
        step_f = step_buf[k]
        if tq < min_p - 1e-12:
            sq = 0.0
        elif step_f > 0.0:
            sq = math.floor(tq / step_f + 1e-12) * step_f
            if sq < min_p - 1e-12:
                sq = 0.0
        else:
            sq = tq
        q_desired_f[i] = sq
        spend_lb += c_i * sq

    rem_left = rem_budget - spend_lb
    if rem_left <= 1e-9:
        return

    # Stage 2: Greedy marginal priority fill-in for any leftover discrete MOQ / case-pack slack:
    prio = np.empty(g_len, dtype=np.float64)
    for k in range(g_len):
        i = group_items[g_start + k]
        q0 = q0_buf[k]
        qh = q_desired_f[i]
        c_i = cost_mat[i, t]
        if q0 <= qh + 1e-12 or c_i <= 0.0:
            prio[k] = -1.0
        else:
            t_val = float(target_mat[i, t])
            denom_cov = t_val if t_val > q0 else q0
            if denom_cov < 1e-9:
                denom_cov = 1e-9
            unfilled_frac = (q0 - qh) / (q0 if q0 > 1e-9 else 1e-9)
            cov_def = (t_val - (inv_pos_f[i] + qh)) / denom_cov
            if cov_def < 0.0:
                cov_def = 0.0
            prio[k] = priority_mat[i, t] * (1.0 + cov_def + unfilled_frac)

    order = np.argsort(-prio)
    while rem_left > 1e-9:
        progressed = False
        for idx_o in range(g_len):
            k = order[idx_o]
            if prio[k] < 0.0:
                break
            i = group_items[g_start + k]
            q0 = q0_buf[k]
            qh = q_desired_f[i]
            if qh >= q0 - 1e-12:
                continue
            c_i = cost_mat[i, t]
            step_f = step_buf[k]
            min_p = min_pos_buf[k]
            if step_f > 0.0:
                inc = min_p if qh <= 1e-12 else step_f
                if qh + inc <= q0 + 1e-12 and c_i * inc <= rem_left + 1e-9:
                    q_desired_f[i] = qh + inc
                    rem_left -= c_i * inc
                    progressed = True
            else:
                if qh <= 1e-12 and min_p > 0.0:
                    if min_p <= q0 + 1e-12 and c_i * min_p <= rem_left + 1e-9:
                        add_all = q0 if (c_i * q0 <= rem_left + 1e-9) else (rem_left / c_i)
                        q_desired_f[i] = add_all
                        rem_left -= c_i * add_all
                        progressed = True
                else:
                    max_add = rem_left / c_i
                    rem_q = q0 - qh
                    add_q = rem_q if rem_q < max_add else max_add
                    if add_q > 1e-12:
                        q_desired_f[i] = qh + add_q
                        rem_left -= c_i * add_q
                        progressed = True
        if not progressed:
            break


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
    has_pipeline_budget: bool,
    group_items: np.ndarray,
    group_offsets: np.ndarray,
    group_budgets: np.ndarray,
    cost_mat: np.ndarray,
    priority_mat: np.ndarray,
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
    order-up-to replenishment with:
    - Order-quantity MOQ (`top_up`, `skip`, or `always`) and case-pack lot multiples (`ceil`, `nearest`, `floor`),
    - Optional finite FIFO shelf-life age-cohort tracking and expiration (`expired_out`),
    - Optional cross-item total pipeline budget enforcement (`on_hand + in_transit + order <= budget`).

    When ``has_pipeline_budget=False``, ``group_offsets`` partitions each item into its own group
    (``n_groups == n_items``), parallelizing across all items via ``prange(n_groups)``.
    When ``has_pipeline_budget=True``, ``group_offsets`` partitions items by budget pool (e.g. per store),
    parallelizing across budget pools while stepping synchronously through ``t = 0 .. n_periods - 1``.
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
    n_groups = len(group_offsets) - 1

    # Shared per-item working state (disjoint across groups g in prange(n_groups)!):
    arrivals_mat = np.zeros((n_items, buf_len), dtype=qty_dtype)
    on_hand_vec = np.empty(n_items, dtype=qty_dtype)
    in_transit_vec = np.zeros(n_items, dtype=qty_dtype)
    backlog_vec = np.zeros(n_items, dtype=qty_dtype)
    inv_pos_f = np.zeros(n_items, dtype=np.float64)
    q_desired_f = np.zeros(n_items, dtype=np.float64)
    cohorts_mat = (
        np.zeros((n_items, max_shelf_life), dtype=qty_dtype)
        if max_shelf_life > 0
        else np.zeros((0, 0), dtype=qty_dtype)
    )

    for g in prange(n_groups):
        g_start = group_offsets[g]
        g_end = group_offsets[g + 1]
        if g_end <= g_start:
            continue

        # Initialize group items:
        for p in range(g_start, g_end):
            i = group_items[p]
            oh0 = initial_on_hand[i]
            if oh0 < zero:
                oh0 = zero
            on_hand_vec[i] = oh0
            in_transit_vec[i] = zero
            backlog_vec[i] = zero
            if max_shelf_life > 0:
                sl_i = int(shelf_life_vec[i])
                if sl_i > 0:
                    cohorts_mat[i, sl_i - 1] = oh0

        for t in range(n_periods):
            is_review = (cycle_time <= 1) or (t % cycle_time == 0)

            # Step 1: Receive arrivals & compute desired raw/MOQ/case-pack order per item:
            for p in range(g_start, g_end):
                i = group_items[p]
                oh = on_hand_vec[i]
                it = in_transit_vec[i]
                bl = backlog_vec[i]
                opening_inv[i, t] = oh

                arr = arrivals_mat[i, t]
                arrivals_out[i, t] = arr
                if arr > zero:
                    oh = oh + arr
                    it = it - arr
                    if is_float and it < 1e-12:
                        it = zero
                    if max_shelf_life > 0:
                        sl_i = int(shelf_life_vec[i])
                        if sl_i > 0:
                            cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + arr

                on_hand_vec[i] = oh
                in_transit_vec[i] = it
                on_hand_before_demand[i, t] = oh
                in_transit_before_order[i, t] = it

                inv_pos = oh + it - bl
                inv_pos_out[i, t] = inv_pos
                inv_pos_f[i] = float(inv_pos)

                if is_review:
                    q_desired_f[i] = _compute_desired_order_float_numba(
                        float(target_mat[i, t]),
                        float(inv_pos),
                        float(min_order_qty_vec[i]),
                        float(order_multiple_vec[i]),
                        float(reorder_point_vec[i]),
                        has_reorder_point,
                        moq_mode_code,
                        pack_round_code,
                        is_float,
                        stockout_eps,
                    )
                else:
                    q_desired_f[i] = 0.0

            # Step 2: Optionally enforce group pipeline budget (on_hand + in_transit + q) * cost <= B_g:
            if has_pipeline_budget and is_review:
                _enforce_group_pipeline_budget_numba(
                    group_items,
                    g_start,
                    g_end,
                    t,
                    group_budgets[g, t],
                    on_hand_vec,
                    in_transit_vec,
                    inv_pos_f,
                    target_mat,
                    min_order_qty_vec,
                    order_multiple_vec,
                    cost_mat,
                    priority_mat,
                    q_desired_f,
                    is_float,
                )

            # Step 3: Place finalized orders, fulfill demand (FIFO if perishable), and expire end-of-life stock:
            for p in range(g_start, g_end):
                i = group_items[p]
                qf = q_desired_f[i]
                if qf <= (stockout_eps if is_float else 0.0):
                    q = zero
                elif is_float:
                    q = demand_mat.dtype.type(qf)
                else:
                    q = demand_mat.dtype.type(int(math.floor(qf + 0.5)))

                order_placed[i, t] = q
                oh = on_hand_vec[i]
                it = in_transit_vec[i]
                bl = backlog_vec[i]
                sl_i = int(shelf_life_vec[i]) if max_shelf_life > 0 else 0

                if q > zero:
                    lt = int(lead_times_mat[i, t])
                    if lt <= 0:
                        oh = oh + q
                        arrivals_out[i, t] = arrivals_out[i, t] + q
                        on_hand_before_demand[i, t] = oh
                        if sl_i > 0:
                            cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + q
                    else:
                        arrivals_mat[i, t + lt] = arrivals_mat[i, t + lt] + q
                        it = it + q

                d = demand_mat[i, t]
                if d < zero:
                    d = zero
                needed = d + bl

                if sl_i > 0:
                    if oh <= zero or needed <= zero:
                        s = zero
                    else:
                        s = _deplete_fifo_numba(cohorts_mat[i], sl_i, needed, zero, is_float)
                    unfulfilled = needed - s
                    if is_float and unfulfilled <= stockout_eps:
                        unfulfilled = zero
                    bl = unfulfilled if (allow_backlog and unfulfilled > zero) else zero

                    # Expire oldest cohort (index 0) and age surviving cohorts by 1 period:
                    exp_u = cohorts_mat[i, 0]
                    if is_float and exp_u < 1e-12:
                        exp_u = zero
                    expired_out[i, t] = exp_u
                    new_oh = zero
                    for a in range(sl_i - 1):
                        v_next = cohorts_mat[i, a + 1]
                        cohorts_mat[i, a] = v_next
                        new_oh = new_oh + v_next
                    cohorts_mat[i, sl_i - 1] = zero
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

                on_hand_vec[i] = oh
                in_transit_vec[i] = it
                backlog_vec[i] = bl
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
    n_items, n_periods = demand_mat.shape
    sl_zeros = np.zeros(n_items, dtype=np.int64)
    g_items = np.arange(n_items, dtype=np.int64)
    g_offs = np.arange(n_items + 1, dtype=np.int64)
    empty_f2d = np.empty((0, 0), dtype=np.float64)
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
        False,
        g_items,
        g_offs,
        empty_f2d,
        empty_f2d,
        empty_f2d,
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
    has_pipeline_budget: bool,
    group_items: np.ndarray,
    group_offsets: np.ndarray,
    group_budgets: np.ndarray,
    cost_mat: np.ndarray,
    priority_mat: np.ndarray,
    stockout_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Dtype-polymorphic (`int64` or `float64`) parallel Monte Carlo kernel simulating ``n_sims``
    independent stochastic lead-time replications with order MOQ, case-pack multiples, optional
    FIFO shelf-life expiration, and optional total pipeline budget enforcement.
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
    n_groups = len(group_offsets) - 1

    tot_sold = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_lost = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_ordered = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_expired = np.zeros((n_sims, n_items), dtype=qty_dtype)
    sum_closing_inv = np.zeros((n_sims, n_items), dtype=qty_dtype)
    stockout_periods = np.zeros((n_sims, n_items), dtype=np.int64)

    for sim in prange(n_sims):
        arrivals_mat = np.zeros((n_items, buf_len), dtype=qty_dtype)
        on_hand_vec = np.empty(n_items, dtype=qty_dtype)
        in_transit_vec = np.zeros(n_items, dtype=qty_dtype)
        backlog_vec = np.zeros(n_items, dtype=qty_dtype)
        inv_pos_f = np.zeros(n_items, dtype=np.float64)
        q_desired_f = np.zeros(n_items, dtype=np.float64)
        cohorts_mat = (
            np.zeros((n_items, max_shelf_life), dtype=qty_dtype)
            if max_shelf_life > 0
            else np.zeros((0, 0), dtype=qty_dtype)
        )

        for g in range(n_groups):
            g_start = group_offsets[g]
            g_end = group_offsets[g + 1]
            if g_end <= g_start:
                continue

            for p in range(g_start, g_end):
                i = group_items[p]
                oh0 = initial_on_hand[i]
                if oh0 < zero:
                    oh0 = zero
                on_hand_vec[i] = oh0
                in_transit_vec[i] = zero
                backlog_vec[i] = zero
                if max_shelf_life > 0:
                    sl_i = int(shelf_life_vec[i])
                    if sl_i > 0:
                        cohorts_mat[i, sl_i - 1] = oh0

            for t in range(n_periods):
                is_review = (cycle_time <= 1) or (t % cycle_time == 0)

                for p in range(g_start, g_end):
                    i = group_items[p]
                    oh = on_hand_vec[i]
                    it = in_transit_vec[i]
                    bl = backlog_vec[i]
                    arr = arrivals_mat[i, t]
                    if arr > zero:
                        oh = oh + arr
                        it = it - arr
                        if is_float and it < 1e-12:
                            it = zero
                        if max_shelf_life > 0:
                            sl_i = int(shelf_life_vec[i])
                            if sl_i > 0:
                                cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + arr
                    on_hand_vec[i] = oh
                    in_transit_vec[i] = it
                    inv_pos = oh + it - bl
                    inv_pos_f[i] = float(inv_pos)

                    if is_review:
                        q_desired_f[i] = _compute_desired_order_float_numba(
                            float(target_mat[i, t]),
                            float(inv_pos),
                            float(min_order_qty_vec[i]),
                            float(order_multiple_vec[i]),
                            float(reorder_point_vec[i]),
                            has_reorder_point,
                            moq_mode_code,
                            pack_round_code,
                            is_float,
                            stockout_eps,
                        )
                    else:
                        q_desired_f[i] = 0.0

                if has_pipeline_budget and is_review:
                    _enforce_group_pipeline_budget_numba(
                        group_items,
                        g_start,
                        g_end,
                        t,
                        group_budgets[g, t],
                        on_hand_vec,
                        in_transit_vec,
                        inv_pos_f,
                        target_mat,
                        min_order_qty_vec,
                        order_multiple_vec,
                        cost_mat,
                        priority_mat,
                        q_desired_f,
                        is_float,
                    )

                for p in range(g_start, g_end):
                    i = group_items[p]
                    qf = q_desired_f[i]
                    if qf <= (stockout_eps if is_float else 0.0):
                        q = zero
                    elif is_float:
                        q = demand_mat.dtype.type(qf)
                    else:
                        q = demand_mat.dtype.type(int(math.floor(qf + 0.5)))

                    if t >= warmup_periods:
                        tot_ordered[sim, i] = tot_ordered[sim, i] + q

                    oh = on_hand_vec[i]
                    it = in_transit_vec[i]
                    bl = backlog_vec[i]
                    sl_i = int(shelf_life_vec[i]) if max_shelf_life > 0 else 0

                    if q > zero:
                        k_lt = item_lt_idx[i]
                        lt = _pmf_quantile_scalar_numba(
                            pmfs[k_lt], int(mins[k_lt]), int(bin_sizes[k_lt]), float(u_cube[sim, i, t])
                        )
                        if lt <= 0:
                            oh = oh + q
                            if sl_i > 0:
                                cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + q
                        else:
                            arrivals_mat[i, t + lt] = arrivals_mat[i, t + lt] + q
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
                            s = _deplete_fifo_numba(cohorts_mat[i], sl_i, needed, zero, is_float)
                        unfulfilled = needed - s
                        if is_float and unfulfilled <= stockout_eps:
                            unfulfilled = zero
                        bl = unfulfilled if (allow_backlog and unfulfilled > zero) else zero
                        exp_u = cohorts_mat[i, 0]
                        if is_float and exp_u < 1e-12:
                            exp_u = zero
                        new_oh = zero
                        for a in range(sl_i - 1):
                            v_next = cohorts_mat[i, a + 1]
                            cohorts_mat[i, a] = v_next
                            new_oh = new_oh + v_next
                        cohorts_mat[i, sl_i - 1] = zero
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

                    on_hand_vec[i] = oh
                    in_transit_vec[i] = it
                    backlog_vec[i] = bl

                    if t >= warmup_periods:
                        tot_sold[sim, i] = tot_sold[sim, i] + s
                        tot_lost[sim, i] = tot_lost[sim, i] + unfulfilled
                        tot_expired[sim, i] = tot_expired[sim, i] + exp_u
                        sum_closing_inv[sim, i] = sum_closing_inv[sim, i] + oh
                        if unfulfilled > (stockout_eps if is_float else zero):
                            stockout_periods[sim, i] += 1

    return tot_sold, tot_lost, tot_ordered, tot_expired, sum_closing_inv, stockout_periods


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
    g_items = np.arange(n_items, dtype=np.int64)
    g_offs = np.arange(n_items + 1, dtype=np.int64)
    empty_f2d = np.empty((0, 0), dtype=np.float64)
    tot_s, tot_l, tot_o, _tot_exp, sum_c, so_p = _simulate_inventory_mc_ext_numba(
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
        False,
        g_items,
        g_offs,
        empty_f2d,
        empty_f2d,
        empty_f2d,
        stockout_eps,
    )
    return tot_s, tot_l, tot_o, sum_c, so_p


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
    has_pipeline_budget: bool,
    group_items: np.ndarray,
    group_offsets: np.ndarray,
    group_budgets: np.ndarray,
    cost_mat: np.ndarray,
    priority_mat: np.ndarray,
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
    Reuses the compiled Numba helpers for order sizing and pipeline budget enforcement.
    """
    n_items, n_periods = demand_mat.shape
    qty_dtype = demand_mat.dtype
    zero = qty_dtype.type(0)
    is_float = stockout_eps > 0.0
    max_lt = int(np.max(lead_times_mat)) if lead_times_mat.size > 0 else 0
    buf_len = n_periods + max(0, max_lt) + 2
    n_groups = len(group_offsets) - 1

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

    arrivals_mat = np.zeros((n_items, buf_len), dtype=qty_dtype)
    on_hand_vec = np.maximum(initial_on_hand, zero).astype(qty_dtype, copy=True)
    in_transit_vec = np.zeros(n_items, dtype=qty_dtype)
    backlog_vec = np.zeros(n_items, dtype=qty_dtype)
    inv_pos_f = np.zeros(n_items, dtype=np.float64)
    q_desired_f = np.zeros(n_items, dtype=np.float64)
    cohorts_mat = np.zeros((n_items, max(1, max_shelf_life)), dtype=qty_dtype)
    for i in range(n_items):
        sl_i = int(shelf_life_vec[i])
        if sl_i > 0:
            cohorts_mat[i, sl_i - 1] = on_hand_vec[i]

    for g in range(n_groups):
        g_start = int(group_offsets[g])
        g_end = int(group_offsets[g + 1])
        if g_end <= g_start:
            continue
        for t in range(n_periods):
            is_review = (cycle_time <= 1) or (t % cycle_time == 0)
            for p in range(g_start, g_end):
                i = int(group_items[p])
                oh = on_hand_vec[i]
                it = in_transit_vec[i]
                bl = backlog_vec[i]
                opening_inv[i, t] = oh
                arr = arrivals_mat[i, t]
                arrivals_out[i, t] = arr
                if arr > zero:
                    oh = oh + arr
                    it = it - arr
                    if is_float and it < 1e-12:
                        it = zero
                    sl_i = int(shelf_life_vec[i])
                    if sl_i > 0:
                        cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + arr
                on_hand_vec[i] = oh
                in_transit_vec[i] = it
                on_hand_before_demand[i, t] = oh
                in_transit_before_order[i, t] = it
                inv_pos = oh + it - bl
                inv_pos_out[i, t] = inv_pos
                inv_pos_f[i] = float(inv_pos)
                if is_review:
                    q_desired_f[i] = _compute_desired_order_float_numba(
                        float(target_mat[i, t]),
                        float(inv_pos),
                        float(min_order_qty_vec[i]),
                        float(order_multiple_vec[i]),
                        float(reorder_point_vec[i]),
                        has_reorder_point,
                        moq_mode_code,
                        pack_round_code,
                        is_float,
                        stockout_eps,
                    )
                else:
                    q_desired_f[i] = 0.0

            if has_pipeline_budget and is_review:
                _enforce_group_pipeline_budget_numba(
                    group_items,
                    g_start,
                    g_end,
                    t,
                    float(group_budgets[g, t]),
                    on_hand_vec,
                    in_transit_vec,
                    inv_pos_f,
                    target_mat,
                    min_order_qty_vec,
                    order_multiple_vec,
                    cost_mat,
                    priority_mat,
                    q_desired_f,
                    is_float,
                )

            for p in range(g_start, g_end):
                i = int(group_items[p])
                qf = q_desired_f[i]
                if qf <= (stockout_eps if is_float else 0.0):
                    q = zero
                elif is_float:
                    q = qty_dtype.type(qf)
                else:
                    q = qty_dtype.type(int(math.floor(qf + 0.5)))

                order_placed[i, t] = q
                oh = on_hand_vec[i]
                it = in_transit_vec[i]
                bl = backlog_vec[i]
                sl_i = int(shelf_life_vec[i])

                if q > zero:
                    lt = int(lead_times_mat[i, t])
                    if lt <= 0:
                        oh = oh + q
                        arrivals_out[i, t] = arrivals_out[i, t] + q
                        on_hand_before_demand[i, t] = oh
                        if sl_i > 0:
                            cohorts_mat[i, sl_i - 1] = cohorts_mat[i, sl_i - 1] + q
                    else:
                        arrivals_mat[i, t + lt] = arrivals_mat[i, t + lt] + q
                        it = it + q

                d = demand_mat[i, t] if demand_mat[i, t] >= zero else zero
                needed = d + bl
                if sl_i > 0:
                    c_view = cohorts_mat[i, :sl_i]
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

                on_hand_vec[i] = oh
                in_transit_vec[i] = it
                backlog_vec[i] = bl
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


def _lead_time_mean_var_vectors(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int,
    lead_time_keys: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve per-row expected lead time ``E[L]`` and lead-time variance ``Var(L)`` for ``df``.
    """
    n_rows = len(df)
    if isinstance(lead_time, (int, float, np.integer, np.floating)):
        return np.full(n_rows, float(lead_time), dtype=np.float64), np.zeros(n_rows, dtype=np.float64)

    def _moments(d: DiscreteDistribution) -> tuple[float, float]:
        sup = d.min + np.arange(len(d.pmf), dtype=np.float64) * d.bin_size
        mu = float(np.dot(sup, d.pmf))
        var = float(np.dot((sup - mu) ** 2, d.pmf))
        return mu, var

    if isinstance(lead_time, DiscreteDistribution) or not lead_time_keys:
        d = lead_time if isinstance(lead_time, DiscreteDistribution) else next(iter(lead_time.values()))
        mu_l, var_l = _moments(d)
        return np.full(n_rows, mu_l, dtype=np.float64), np.full(n_rows, var_l, dtype=np.float64)

    moment_map: dict[Any, tuple[float, float]] = {}
    for k, d in lead_time.items():
        mv = _moments(d)
        moment_map[k] = mv
        moment_map[str(k)] = mv
    default_mv = next(iter(moment_map.values()))

    mu_vec = np.empty(n_rows, dtype=np.float64)
    var_vec = np.empty(n_rows, dtype=np.float64)
    if len(lead_time_keys) == 1:
        col = lead_time_keys[0]
        for i, val in enumerate(df[col].to_numpy()):
            mv = moment_map.get(val, moment_map.get(str(val), default_mv))
            mu_vec[i] = mv[0]
            var_vec[i] = mv[1]
    else:
        for i, row_vals in enumerate(df[lead_time_keys].itertuples(index=False, name=None)):
            mv = moment_map.get(row_vals, moment_map.get(str(row_vals), default_mv))
            mu_vec[i] = mv[0]
            var_vec[i] = mv[1]
    return mu_vec, var_vec


# Preset rounding map for `quantile_rounding="regime_adaptive"` (or `kings_rounding="regime_adaptive"`):
# uses nearest-integer `"round"` on `intermittent` series to prevent discrete `+1` ceiling dead-stock
# bloat across slow-moving C-items, while keeping conservative `"ceil"` on `smooth`, `erratic`, and `lumpy`.
REGIME_ADAPTIVE_ROUNDING: dict[str, str] = {
    "smooth": "ceil",
    "erratic": "ceil",
    "lumpy": "ceil",
    "intermittent": "round",
}


def _resolve_row_regime_names(df: pd.DataFrame) -> np.ndarray:
    """Return lowercase SBC regime name (`'smooth'`, `'erratic'`, `'intermittent'`, `'lumpy'`) per row."""
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    if "demand_regime_name" in df.columns:
        return (
            df["demand_regime_name"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"nan": "intermittent", "none": "intermittent"})
            .to_numpy(dtype=object)
        )
    if "demand_regime" in df.columns:
        codes = df["demand_regime"].fillna(2).to_numpy(dtype=int)
        return np.array([DEMAND_REGIME_NAMES.get(int(c), "intermittent") for c in codes], dtype=object)
    raise ValueError(
        "Regime-specific inventory policy requires 'demand_regime_name' or 'demand_regime' on the DataFrame."
    )


def _resolve_per_row_service_levels(
    df: pd.DataFrame,
    service_level: float | dict[Any, float] | None,
    default_sl: float = 0.95,
    strict_open_interval: bool = False,
) -> np.ndarray:
    """
    Resolve a 1D float64 vector of target service levels ``alphas`` of length ``len(df)`` from:
    - a per-regime dictionary ``dict[str | int, float]`` (e.g. ``{"smooth": 0.98, "intermittent": 0.85}``),
    - an existing ``df["service_level"]`` column when ``service_level is None``, or
    - a scalar float.
    """
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    n = len(df)
    if isinstance(service_level, dict):
        norm_map: dict[str, float] = {}
        fallback_val = float(service_level.get("default", default_sl))
        for k, v in service_level.items():
            fv = float(v)
            if isinstance(k, (int, np.integer)):
                rname = DEMAND_REGIME_NAMES.get(int(k))
                if rname is None:
                    raise ValueError(f"Unknown demand_regime code {k} in service_level dict.")
                norm_map[rname] = fv
            else:
                ks = str(k).strip().lower()
                if ks != "default" and ks not in DEMAND_REGIME_NAMES.values():
                    raise ValueError(
                        f"Unknown demand regime {k!r} in service_level dict. "
                        f"Expected {list(DEMAND_REGIME_NAMES.values())} or 'default'."
                    )
                norm_map[ks] = fv
        reg_names = _resolve_row_regime_names(df)
        alphas = np.array([norm_map.get(str(r), fallback_val) for r in reg_names], dtype=np.float64)
    elif service_level is None and "service_level" in df.columns:
        alphas = df["service_level"].to_numpy(dtype=np.float64)
    else:
        sl = float(default_sl if service_level is None else service_level)
        alphas = np.full(n, sl, dtype=np.float64)

    if strict_open_interval:
        if np.any((alphas <= 0.0) | (alphas >= 1.0)):
            raise ValueError("'service_level' values must lie strictly between 0 and 1 for King's formula.")
    else:
        if np.any((alphas < 0.0) | (alphas > 1.0)):
            raise ValueError("'service_level' values must lie between 0 and 1.")
    return alphas


def _resolve_per_row_rounding_is_round(
    df: pd.DataFrame,
    rounding: str | dict[Any, str],
    param_name: str = "quantile_rounding",
) -> np.ndarray:
    """
    Return a boolean mask of length ``len(df)`` that is ``True`` where nearest-integer ``"round"``
    is requested and ``False`` where ceiling ``"ceil"`` is requested.

    Supports ``"ceil"``, ``"round"``, ``"regime_adaptive"`` (:data:`REGIME_ADAPTIVE_ROUNDING`),
    or a custom per-regime ``dict[str | int, str]``.
    """
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    n = len(df)
    if isinstance(rounding, str):
        r_norm = rounding.strip().lower()
        if r_norm == "ceil":
            return np.zeros(n, dtype=bool)
        if r_norm == "round":
            return np.ones(n, dtype=bool)
        if r_norm == "regime_adaptive":
            rounding_map = dict(REGIME_ADAPTIVE_ROUNDING)
        else:
            raise ValueError(
                f"Unsupported {param_name} '{rounding}'. Choose from 'ceil', 'round', 'regime_adaptive', or a dict."
            )
    elif isinstance(rounding, dict):
        rounding_map = {}
        for k, v in rounding.items():
            vs = str(v).strip().lower()
            if vs not in ("ceil", "round"):
                raise ValueError(f"Invalid rounding mode {v!r} in {param_name}; expected 'ceil' or 'round'.")
            if isinstance(k, (int, np.integer)):
                rname = DEMAND_REGIME_NAMES.get(int(k))
                if rname is None:
                    raise ValueError(f"Unknown demand_regime code {k} in {param_name}.")
                rounding_map[rname] = vs
            else:
                ks = str(k).strip().lower()
                if ks != "default" and ks not in DEMAND_REGIME_NAMES.values():
                    raise ValueError(f"Unknown demand regime {k!r} in {param_name}.")
                rounding_map[ks] = vs
    else:
        raise TypeError(f"'{param_name}' must be a str or dict.")

    default_mode = rounding_map.get("default", "ceil")
    reg_names = _resolve_row_regime_names(df)
    return np.array([rounding_map.get(str(r), default_mode) == "round" for r in reg_names], dtype=bool)


def _discover_forecast_horizon_cols(
    df: pd.DataFrame,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
) -> list[str]:
    """
    Return horizon-ordered daily point forecast columns ``[h=0, h=1, ..., h=H-1]``.
    """
    if forecast_cols is not None:
        cols = list(forecast_cols)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Forecast columns missing from DataFrame: {missing}")
        if not cols:
            raise ValueError("'forecast_cols' must contain at least one column.")
        return cols

    attached_schema = df.attrs.get("forecast_schema")
    if (
        attached_schema is not None
        and forecast_prefix == "target_t_plus_"
        and forecast_suffix == "_mu"
        and getattr(attached_schema, "target_cols", None)
    ):
        schema_cols = list(attached_schema.mean_cols())
        if schema_cols and all(c in df.columns for c in schema_cols):
            return schema_cols

    parsed: list[tuple[int, str]] = []
    plen = len(forecast_prefix)
    slen = len(forecast_suffix)
    for col in df.columns:
        if not (col.startswith(forecast_prefix) and (slen == 0 or col.endswith(forecast_suffix))):
            continue
        mid = col[plen : len(col) - slen if slen > 0 else len(col)]
        if mid.isdigit():
            parsed.append((int(mid), col))
    if not parsed:
        raise ValueError(
            f"No forecast horizon columns matching '{forecast_prefix}<h>{forecast_suffix}' found on DataFrame."
        )
    parsed.sort(key=lambda pair: pair[0])
    expected_offsets = list(range(len(parsed)))
    actual_offsets = [h for h, _ in parsed]
    if actual_offsets != expected_offsets:
        raise ValueError(
            f"Forecast horizon columns must cover contiguous offsets 0..{len(parsed) - 1}, "
            f"got offsets {actual_offsets}."
        )
    return [col for _, col in parsed]


def _sum_forecast_over_exposure(
    df: pd.DataFrame,
    exposure_mean: np.ndarray,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
) -> np.ndarray:
    """
    Sum daily point forecasts over each row's expected exposure window ``M_i = E[L_i] + R``:

        CS_i = sum_{h=0}^{floor(M_i) - 1} f_{i, h} + (M_i - floor(M_i)) * f_{i, floor(M_i)}

    When ``M_i`` is an integer, this is the exact ``M_i``-day forecast sum; when ``f_{i, h} = mu_D``
    is constant across horizons, this reduces identically to ``(E[L_i] + R) * mu_D``.
    """
    ordered_cols = _discover_forecast_horizon_cols(
        df,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
    )
    n_rows = len(df)
    n_horizons = len(ordered_cols)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)

    exposure = np.maximum(0.0, np.asarray(exposure_mean, dtype=np.float64))
    exposure = np.where(np.abs(exposure - np.round(exposure)) < 1e-12, np.round(exposure), exposure)
    max_exp = float(np.max(exposure))
    if max_exp > float(n_horizons) + 1e-9:
        raise ValueError(
            f"Forecast horizon H={n_horizons} is shorter than required exposure "
            f"max(E[L] + cycle_time)={max_exp:.4g}."
        )
    exposure = np.minimum(exposure, float(n_horizons))

    fcst_mat = df[ordered_cols].to_numpy(dtype=np.float64)
    fcst_mat = np.maximum(0.0, np.nan_to_num(fcst_mat, nan=0.0, posinf=0.0, neginf=0.0))

    csum = np.empty((n_rows, n_horizons + 1), dtype=np.float64)
    csum[:, 0] = 0.0
    np.cumsum(fcst_mat, axis=1, out=csum[:, 1:])

    m = np.floor(exposure).astype(np.int64)
    frac = exposure - m
    row_idx = np.arange(n_rows, dtype=np.int64)
    cycle_stock = csum[row_idx, m]
    has_frac = frac > 1e-12
    if np.any(has_frac):
        m_safe = np.minimum(m, n_horizons - 1)
        cycle_stock = cycle_stock + np.where(has_frac, frac * fcst_mat[row_idx, m_safe], 0.0)
    return cycle_stock


def _compute_historical_demand_moments(
    out: pd.DataFrame,
    history: pd.DataFrame | None,
    ts_id_cols: list[str] | None,
    period_col: str,
    var_col: str,
    window: int,
    method_norm: str,
    missing_history_hint: str = "",
    seasonal_period: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute or retrieve cached causal historical daily demand moments ``(mu_d, std_d)``
    over the trailing ``window`` periods (``method_norm="trailing"``) or trailing
    ``max(2, window // seasonal_period)`` same-cycle observations (``method_norm="seasonal"``).
    """
    sp = max(1, int(seasonal_period))
    cache_suffix = f"_{sp}" if (method_norm == "seasonal" and sp != 7) else ""
    mu_cache_col = f"_kings_mu_d_{method_norm}_{int(window)}{cache_suffix}"
    std_cache_col = f"_kings_std_d_{method_norm}_{int(window)}{cache_suffix}"
    if mu_cache_col in out.columns and std_cache_col in out.columns:
        return (
            out[mu_cache_col].to_numpy(dtype=np.float64),
            out[std_cache_col].to_numpy(dtype=np.float64),
        )

    if history is None:
        suffix = f" {missing_history_hint}".rstrip()
        raise ValueError(f"'history' DataFrame is required when method='{method_norm}'.{suffix}")
    id_cols = list(ts_id_cols) if ts_id_cols else [
        c for c in ("store_id", "item_id") if c in out.columns and c in history.columns
    ]
    if not id_cols:
        id_cols = [c for c in ("id", "item_id") if c in out.columns and c in history.columns]
    if not id_cols:
        raise ValueError("Could not infer 'ts_id_cols' shared between 'df' and 'history'.")

    dense_hist = DenseHistory.from_frame(history, id_cols, period_col, var_col)
    r, c = dense_hist.locate(out)
    hist_mat = dense_hist.matrix
    if method_norm == "seasonal":
        n_seasons = max(2, int(window) // sp)
        offsets = -sp * np.arange(1, n_seasons + 1)
    else:
        offsets = np.arange(-max(2, int(window)), 0)

    idx = c[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < hist_mat.shape[1]) & (r[:, None] >= 0) & (c[:, None] >= 0)
    vals = np.where(
        valid,
        hist_mat[np.clip(r, 0, None)[:, None], np.clip(idx, 0, hist_mat.shape[1] - 1)],
        np.nan,
    )
    n_valid = np.sum(np.isfinite(vals), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu_d = np.where(n_valid > 0, np.nanmean(vals, axis=1), 0.0)
        std_d = np.where(n_valid > 1, np.nanstd(vals, axis=1, ddof=1), 0.0)
    mu_d = np.nan_to_num(mu_d, nan=0.0, posinf=0.0, neginf=0.0)
    std_d = np.nan_to_num(std_d, nan=0.0, posinf=0.0, neginf=0.0)
    return mu_d, std_d


def compute_kings_target_inventory(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    service_level: float | dict[Any, float] = 0.95,
    history: pd.DataFrame | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    window: int = 56,
    method: str = "trailing",
    rounding: str | dict[Any, str] = "round",
    target_col: str = "target_inventory",
    dist_col: str = "demand_distribution",
    seasonal_period: int | None = None,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Computes order-up-to target inventory ``S_t`` using **King's Formula** (Normal approximation
    for demand during stochastic lead time + review period):

        mu_DDLT    = (E[L] + R) * mu_D
        sigma_King = sqrt((E[L] + R) * sigma_D^2 + Var(L) * mu_D^2)
        SS_King    = Phi^{-1}(alpha) * sigma_King
        S_King     = round_or_ceil(max(0, mu_DDLT + SS_King))

    Parameters
    ----------
    df : pd.DataFrame
        Decision rows (one row per SKU and decision period ``period_col``).
    lead_time : DiscreteDistribution | dict | int
        Replenishment lead-time distribution(s) or deterministic integer lead time.
    lead_time_keys : list[str], optional
        Columns mapping each row to its lead-time distribution when ``lead_time`` is a dict.
    cycle_time : int, default 1
        Review period ``R`` in periods.
    service_level : float, default 0.95
        Target cycle service level (instock quantile ``alpha in (0, 1)``).
    history : pd.DataFrame, optional
        Long historical demand panel ``(ts_id_cols, period_col, var_col)`` required when
        ``method in ("trailing", "seasonal")``.
    ts_id_cols : list[str], optional
        Series identifier columns (inferred from ``df`` if omitted).
    period_col, var_col : str
        Period and demand column names in ``history``.
    window : int, default 56
        Trailing historical window length in periods for ``method="trailing"`` (or
        ``window // seasonal_period`` seasonal cycles for ``method="seasonal"``).
    method : {"trailing", "seasonal", "model"}, default "trailing"
        How per-period demand mean ``mu_D`` and standard deviation ``sigma_D`` are estimated:
        - ``"trailing"``: sample mean and sample std (``ddof=1``) over the trailing ``window``
          periods ``[t - window, t)`` strictly before decision period ``t``.
        - ``"seasonal"``: sample mean and sample std over the last ``max(2, window // seasonal_period)``
          same-season observations strictly before decision period ``t``.
        - ``"model"``: uses the forecaster's predicted distribution moments on ``df`` (from
          ``dist_col`` if present, or from ``target_t_plus_<h>_mu`` and trailing ``sigma_D``)
          combined with Gaussian quantile ``Phi^{-1}(alpha)``.
    rounding : {"round", "ceil"}, default "round"
        Whether to round continuous ``mu_DDLT + z_alpha * sigma_King`` to nearest integer
        (``"round"``) or round up (``"ceil"``).
    target_col : str, default "target_inventory"
        Output column name written to the returned DataFrame copy.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``target_col``, ``kings_cycle_stock``, ``kings_safety_stock``,
        and ``kings_sigma`` columns populated.
    """
    method_norm = method.lower().strip()
    if method_norm not in ("trailing", "seasonal", "model"):
        raise ValueError(f"Unsupported King's formula method '{method}'. Choose from 'trailing', 'seasonal', 'model'.")

    out = df.copy()
    alphas = _resolve_per_row_service_levels(out, service_level, default_sl=0.95, strict_open_interval=True)
    is_cont_round = isinstance(rounding, str) and rounding.strip().lower() in ("none", "exact", "continuous")
    use_round_mask = (
        np.zeros(len(out), dtype=bool)
        if is_cont_round
        else _resolve_per_row_rounding_is_round(out, rounding, param_name="rounding")
    )
    mu_lt, var_lt = _lead_time_mean_var_vectors(out, lead_time, lead_time_keys)
    exposure_mean = mu_lt + float(cycle_time)
    z_alpha = norm.ppf(alphas)

    if method_norm == "model" and dist_col in out.columns and out[dist_col].notna().all():
        distrs = list(out[dist_col])
        mu_ddlt = np.array([float(d.mean()) for d in distrs], dtype=np.float64)
        sigma_king = np.array([float(d.std()) for d in distrs], dtype=np.float64)
    else:
        hist_method = "trailing" if method_norm == "model" else method_norm
        eff_sp = int(seasonal_period) if seasonal_period is not None else parse_time_granularity(freq).primary_seasonal_period
        mu_d, std_d = _compute_historical_demand_moments(
            out=out,
            history=history,
            ts_id_cols=ts_id_cols,
            period_col=period_col,
            var_col=var_col,
            window=window,
            method_norm=hist_method,
            missing_history_hint=f"(and '{dist_col}' is absent)" if method_norm == "model" else "",
            seasonal_period=eff_sp,
        )
        if method_norm == "model":
            try:
                mu_cols = _discover_forecast_horizon_cols(out)
            except ValueError:
                mu_cols = []
            if mu_cols:
                mu_d = np.nanmean(out[mu_cols].to_numpy(dtype=np.float64), axis=1)
                mu_d = np.nan_to_num(mu_d, nan=0.0, posinf=0.0, neginf=0.0)

        mu_ddlt = exposure_mean * mu_d
        sigma_king = np.sqrt(np.maximum(0.0, exposure_mean * (std_d ** 2) + var_lt * (mu_d ** 2)))

    safety_stock = z_alpha * sigma_king
    raw_target = np.maximum(0.0, mu_ddlt + safety_stock)
    if is_cont_round:
        target_inv = raw_target.astype(np.float64)
    elif np.all(use_round_mask):
        target_inv = np.round(raw_target).astype(np.int64)
    elif not np.any(use_round_mask):
        target_inv = np.ceil(raw_target).astype(np.int64)
    else:
        target_inv = np.where(use_round_mask, np.round(raw_target), np.ceil(raw_target)).astype(np.int64)

    out["kings_cycle_stock"] = mu_ddlt
    out["kings_safety_stock"] = safety_stock
    out["kings_sigma"] = sigma_king
    out[target_col] = target_inv
    return out


def compute_forecast_kings_target_inventory(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    service_level: float | dict[Any, float] = 0.95,
    history: pd.DataFrame | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    window: int = 56,
    kings_method: str = "trailing",
    rounding: str | dict[Any, str] = "round",
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    target_col: str = "target_inventory",
    seasonal_period: int | None = None,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Computes hybrid order-up-to target inventory ``S_t`` combining a **forward-looking ML/GLM
    forecast cycle stock** over the next ``M = E[L] + R`` days with **King's Formula safety stock**:

        M          = E[L] + R
        CS_fcst    = sum_{h=0}^{floor(M)-1} hat_mu_{t+h} + (M - floor(M)) * hat_mu_{t+floor(M)}
        sigma_King = sqrt((E[L] + R) * sigma_D^2 + Var(L) * mu_D^2)
        SS_King    = Phi^{-1}(alpha) * sigma_King
        S_hybrid   = round_or_ceil(max(0, CS_fcst + SS_King))

    Why this policy is useful
    -------------------------
    Isolates the operational benefit of replacing backward-looking trailing average cycle stock
    ``(E[L] + R) * mu_D`` with covariate-aware multi-horizon forecasts (capturing upcoming day-of-week,
    price, SNAP, and holiday effects over ``E[L] + R`` days) while keeping the classical Gaussian
    King's safety-stock buffer unchanged. Comparing Pure King's vs. ``forecast_kings`` vs. exact
    ``DDLT`` convolution cleanly separates **point-forecast cycle-stock value** from **non-Gaussian
    distributional convolution safety-stock value**.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``target_col``, ``forecast_cycle_stock``, ``kings_safety_stock``,
        and ``kings_sigma`` columns populated.
    """
    method_norm = kings_method.lower().strip()
    if method_norm not in ("trailing", "seasonal"):
        raise ValueError(
            f"Unsupported kings_method '{kings_method}' for forecast_kings. Choose from 'trailing' or 'seasonal'."
        )

    out = df.copy()
    alphas = _resolve_per_row_service_levels(out, service_level, default_sl=0.95, strict_open_interval=True)
    is_cont_round = isinstance(rounding, str) and rounding.strip().lower() in ("none", "exact", "continuous")
    use_round_mask = (
        np.zeros(len(out), dtype=bool)
        if is_cont_round
        else _resolve_per_row_rounding_is_round(out, rounding, param_name="rounding")
    )
    mu_lt, var_lt = _lead_time_mean_var_vectors(out, lead_time, lead_time_keys)
    exposure_mean = mu_lt + float(cycle_time)
    z_alpha = norm.ppf(alphas)

    cycle_stock = _sum_forecast_over_exposure(
        out,
        exposure_mean=exposure_mean,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
    )
    eff_sp = int(seasonal_period) if seasonal_period is not None else parse_time_granularity(freq).primary_seasonal_period
    mu_d, std_d = _compute_historical_demand_moments(
        out=out,
        history=history,
        ts_id_cols=ts_id_cols,
        period_col=period_col,
        var_col=var_col,
        window=window,
        method_norm=method_norm,
        seasonal_period=eff_sp,
    )
    sigma_king = np.sqrt(np.maximum(0.0, exposure_mean * (std_d ** 2) + var_lt * (mu_d ** 2)))
    safety_stock = z_alpha * sigma_king
    raw_target = np.maximum(0.0, cycle_stock + safety_stock)

    if is_cont_round:
        target_inv = raw_target.astype(np.float64)
    elif np.all(use_round_mask):
        target_inv = np.round(raw_target).astype(np.int64)
    elif not np.any(use_round_mask):
        target_inv = np.ceil(raw_target).astype(np.int64)
    else:
        target_inv = np.where(use_round_mask, np.round(raw_target), np.ceil(raw_target)).astype(np.int64)

    out["forecast_cycle_stock"] = cycle_stock
    out["kings_safety_stock"] = safety_stock
    out["kings_sigma"] = sigma_king
    out[target_col] = target_inv
    return out


def _normalize_economic_aliases(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "sell_price" not in out.columns and "price" in out.columns:
        out["sell_price"] = out["price"]
    if "purchase_cost" not in out.columns and "cost" in out.columns:
        out["purchase_cost"] = out["cost"]
    if "shortage_penalty" not in out.columns and "shortage_cost" in out.columns:
        out["shortage_penalty"] = out["shortage_cost"]
    return out


def _resolve_quantity_dtype(
    quantity_dtype: str,
    df: pd.DataFrame,
    demand_col: str = "target_t_plus_0",
    target_col: str = "target_inventory",
    dist_col: str = "demand_distribution",
) -> str:
    """Resolve `'int'`, `'float'`, or `'auto'` into canonical `'int'` or `'float'`."""
    q_norm = str(quantity_dtype).strip().lower()
    if q_norm in ("int", "int64", "integer", "discrete"):
        return "int"
    if q_norm in ("float", "float64", "continuous"):
        return "float"
    if q_norm != "auto":
        raise ValueError(
            f"Unsupported quantity_dtype={quantity_dtype!r}. Choose from 'int', 'float', or 'auto'."
        )
    if dist_col in df.columns and len(df) > 0:
        non_null = df[dist_col].dropna()
        if len(non_null) > 0 and not isinstance(non_null.iloc[0], DiscreteDistribution):
            return "float"
    for col in (demand_col, target_col):
        if col in df.columns and pd.api.types.is_float_dtype(df[col].dtype):
            vals = df[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) > 0 and np.any(np.abs(vals - np.rint(vals)) > 1e-9):
                return "float"
    return "int"


def _resolve_quantile_targets(
    df: pd.DataFrame,
    service_level: float | dict[Any, float] | None = 0.95,
    quantile_rounding: str | dict[Any, str] = "ceil",
    target_col: str = "target_inventory",
    dist_col: str = "demand_distribution",
) -> pd.DataFrame:
    out = df.copy()
    if dist_col not in out.columns:
        if target_col in out.columns:
            logger.info("'%s' not present; using existing '%s' column.", dist_col, target_col)
            return out
        raise ValueError(f"Column '{dist_col}' is required to compute target inventory with policy='quantile'.")

    alphas = np.ascontiguousarray(
        _resolve_per_row_service_levels(out, service_level, default_sl=0.95, strict_open_interval=False),
        dtype=np.float64,
    )
    distrs = list(out[dist_col])
    is_cont_round = isinstance(quantile_rounding, str) and quantile_rounding.strip().lower() in (
        "none",
        "exact",
        "continuous",
    )
    all_discrete = all(isinstance(d, DiscreteDistribution) for d in distrs)

    if is_cont_round or not all_discrete:
        q_float = np.empty(len(distrs), dtype=np.float64)
        for idx, (d, a) in enumerate(zip(distrs, alphas)):
            q_val = np.atleast_1d(d.quantile(float(a)))[0]
            q_float[idx] = max(0.0, float(q_val))
        out[target_col] = q_float
        return out

    use_round_mask = _resolve_per_row_rounding_is_round(
        out, quantile_rounding, param_name="quantile_rounding"
    )
    pmfs = NumbaList()
    mins = np.empty(len(distrs), dtype=np.int64)
    bin_sizes = np.empty(len(distrs), dtype=np.int64)
    for idx, d in enumerate(distrs):
        pmfs.append(d.pmf)
        mins[idx] = int(d.min)
        bin_sizes[idx] = int(d.bin_size)

    if np.all(use_round_mask):
        out[target_col] = _batch_pmf_quantiles_round_numba(pmfs, mins, bin_sizes, alphas)
    elif not np.any(use_round_mask):
        out[target_col] = _batch_pmf_quantiles_numba(pmfs, mins, bin_sizes, alphas)
    else:
        q_ceil = _batch_pmf_quantiles_numba(pmfs, mins, bin_sizes, alphas)
        q_round = _batch_pmf_quantiles_round_numba(pmfs, mins, bin_sizes, alphas)
        out[target_col] = np.where(use_round_mask, q_round, q_ceil)
    return out


def _resolve_newsvendor_exact(
    out: pd.DataFrame,
    budget: float | dict[Any, float],
    quantile_rounding: str,
    target_col: str,
    dist_col: str,
    group_cols: list[str] | None,
) -> pd.DataFrame:
    if dist_col not in out.columns:
        raise ValueError(f"Column '{dist_col}' is required to compute target inventory with policy='newsvendor'.")
    nv_budget = budget if isinstance(budget, dict) else float(budget)
    r_norm = quantile_rounding.strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        r_norm = "ceil"
    if dist_col != "demand_distribution":
        out = out.rename(columns={dist_col: "demand_distribution"})
    return _solve_multi_product_newsvendor(
        out,
        total_budget=nv_budget,
        out_col_name=target_col,
        group_cols=group_cols,
        quantile_rounding=r_norm,
    )


def _resolve_newsvendor_kings(
    out: pd.DataFrame,
    *,
    use_forecast: bool,
    budget: float | dict[Any, float],
    kings_rounding: str,
    kings_window: int,
    kings_method: str,
    forecast_cols: list[str] | None,
    forecast_prefix: str,
    forecast_suffix: str,
    seasonal_period: int | None,
    context: PolicyContext,
) -> pd.DataFrame:
    p_label = "newsvendor_forecast_kings" if use_forecast else "newsvendor_kings"
    missing_econ = [c for c in ("sell_price", "purchase_cost", "shortage_penalty") if c not in out.columns]
    if missing_econ:
        raise ValueError(f"Economic columns {missing_econ} are required when policy='{p_label}'.")
    r_norm = kings_rounding.strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(f"kings_rounding must be 'ceil', 'round', or 'none' when policy='{p_label}'.")

    mu_lt, var_lt = _lead_time_mean_var_vectors(out, context.lead_time, context.lead_time_keys)
    exposure_mean = mu_lt + float(context.cycle_time)
    eff_sp = (
        int(seasonal_period)
        if seasonal_period is not None
        else parse_time_granularity(context.freq).primary_seasonal_period
    )
    hist_method = "trailing" if kings_method.lower().strip() == "model" else kings_method.lower().strip()
    mu_d, std_d = _compute_historical_demand_moments(
        out=out,
        history=context.history,
        ts_id_cols=context.ts_id_cols,
        period_col=context.period_col,
        var_col=context.var_col,
        window=kings_window,
        method_norm=hist_method,
        seasonal_period=eff_sp,
    )
    sigma_king = np.sqrt(np.maximum(0.0, exposure_mean * (std_d ** 2) + var_lt * (mu_d ** 2)))
    if use_forecast:
        mu_ddlt = _sum_forecast_over_exposure(
            out,
            exposure_mean=exposure_mean,
            forecast_cols=forecast_cols,
            forecast_prefix=forecast_prefix,
            forecast_suffix=forecast_suffix,
        )
        out["forecast_cycle_stock"] = mu_ddlt
    else:
        mu_ddlt = exposure_mean * mu_d
        out["kings_cycle_stock"] = mu_ddlt
    out["kings_sigma"] = sigma_king
    nv_budget = budget if isinstance(budget, dict) else float(budget)
    return _solve_multi_product_newsvendor_kings(
        out,
        mu_ddlt=mu_ddlt,
        sigma_king=sigma_king,
        total_budget=nv_budget,
        out_col_name=context.target_col,
        group_cols=context.group_cols,
        rounding=r_norm,
    )


def resolve_target_inventory(
    df: pd.DataFrame,
    policy: str | ReplenishmentPolicy = "auto",
    service_level: float | dict[Any, float] | None = 0.95,
    budget: float | dict[Any, float] | None = None,
    target_col: str = "target_inventory",
    dist_col: str = "demand_distribution",
    group_cols: list[str] | None = None,
    quantile_rounding: str | dict[Any, str] | None = None,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    history: pd.DataFrame | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    kings_window: int = 56,
    kings_method: str = "trailing",
    kings_rounding: str | dict[Any, str] | None = None,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    seasonal_period: int | None = None,
    freq: str = "D",
    quantity_dtype: str = "int",
) -> pd.DataFrame:
    """
    Computes or validates `target_col` on `df` using either a composable
    :class:`~opti_stock.inventory.policies.ReplenishmentPolicy` strategy object
    (`QuantilePolicy`, `KingsPolicy`, `ForecastKingsPolicy`, `NewsvendorPolicy`, `PrecomputedPolicy`,
    `AutoPolicy`) or a legacy policy name string (`"auto"`, `"quantile"`, `"kings"`,
    `"forecast_kings"`, `"newsvendor"`, `"newsvendor_kings"`, `"newsvendor_forecast_kings"`,
    `"precomputed"`).
    """
    out = _normalize_economic_aliases(df)
    resolved_qdtype = _resolve_quantity_dtype(
        quantity_dtype, out, target_col=target_col, dist_col=dist_col
    )
    policy_obj = coerce_policy(
        policy,
        service_level=service_level,
        budget=budget,
        quantile_rounding="auto" if quantile_rounding is None else quantile_rounding,
        kings_window=kings_window,
        kings_method=kings_method,
        kings_rounding="auto" if kings_rounding is None else kings_rounding,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
        seasonal_period=seasonal_period,
    )
    ctx = PolicyContext(
        lead_time=lead_time,
        lead_time_keys=lead_time_keys,
        cycle_time=cycle_time,
        target_col=target_col,
        dist_col=dist_col,
        group_cols=group_cols,
        history=history,
        ts_id_cols=ts_id_cols,
        period_col=period_col,
        var_col=var_col,
        freq=freq,
        quantity_dtype=resolved_qdtype,
    )
    return policy_obj.resolve(out, ctx)


def compute_simulation_kpis(
    trajectory_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    item_id_cols: list[str] | None = None,
    period_col: str = "day",
) -> pd.DataFrame:
    """
    Aggregates operational and economic inventory simulation KPIs overall or by `group_cols`.

    KPI Definitions
    ---------------
    - `fill_rate`: `total_sold / total_demand` (proportion of unit demand fulfilled immediately; `1.0` if `total_demand == 0`).
    - `stockout_frequency`: fraction of item-periods with `lost_sales > 0`.
    - `cycle_service_level`: `1.0 - stockout_frequency` (fraction of item-periods with zero stockout).
    - `avg_closing_inv`: mean closing on-hand inventory per item-period.
    - `avg_on_hand`: mean on-hand inventory after shipment arrivals and before demand.
    - `avg_in_transit`: mean in-transit pipeline inventory at end of period.
    - `inventory_turnover`: `total_sold / avg_closing_inv`.
    - Financial KPIs (included automatically when price/cost columns exist):
      `total_revenue`, `total_purchase_cost`, `total_holding_cost`, `total_shortage_cost`,
      `total_profit`, and `profit_margin_pct` (`100 * total_profit / total_revenue`).

    Where it is used
    ----------------
    Called by `InventorySimulator.run` (for `summary_df`, `item_summary_df`, `group_summary_df`)
    and `InventorySimulationResult.summarize`.
    """
    valid_groups = [c for c in (group_cols or []) if c in trajectory_df.columns]
    id_cols = [c for c in (item_id_cols or ["item_id"]) if c in trajectory_df.columns]
    has_econ = all(
        c in trajectory_df.columns
        for c in ("revenue", "purchase_spend", "holding_cost", "shortage_cost", "net_profit")
    )

    if valid_groups:
        grouped = trajectory_df.groupby(valid_groups, observed=True)
    else:
        grouped = [((), trajectory_df)]

    is_float_qty = bool(
        "demand" in trajectory_df.columns and pd.api.types.is_float_dtype(trajectory_df["demand"].dtype)
    )
    so_eps = 1e-9 if is_float_qty else 0.0

    rows = []
    for g_key, gdf in grouped:
        if not isinstance(g_key, tuple):
            g_key = (g_key,)
        n_item_days = len(gdf)
        n_days = gdf[period_col].nunique() if period_col in gdf.columns else n_item_days
        n_items = gdf[id_cols].drop_duplicates().shape[0] if id_cols else max(1, n_item_days // max(1, n_days))

        has_exp_col = "expired" in gdf.columns
        if is_float_qty:
            tot_demand: int | float = round(float(gdf["demand"].sum()), 4)
            tot_sold: int | float = round(float(gdf["sold"].sum()), 4)
            tot_lost: int | float = round(float(gdf["lost_sales"].sum()), 4)
            tot_ordered: int | float = round(float(gdf["order_placed"].sum()), 4)
            tot_arrivals: int | float = round(float(gdf["arrivals"].sum()), 4)
            raw_exp = float(gdf["expired"].sum()) if has_exp_col else 0.0
            tot_expired: int | float = round(raw_exp, 4)
            raw_dem = float(gdf["demand"].sum())
            raw_sold = float(gdf["sold"].sum())
        else:
            tot_demand = int(gdf["demand"].sum())
            tot_sold = int(gdf["sold"].sum())
            tot_lost = int(gdf["lost_sales"].sum())
            tot_ordered = int(gdf["order_placed"].sum())
            tot_arrivals = int(gdf["arrivals"].sum())
            tot_expired = int(gdf["expired"].sum()) if has_exp_col else 0
            raw_exp = float(tot_expired)
            raw_dem = float(tot_demand)
            raw_sold = float(tot_sold)

        fill_rate = float(raw_sold / raw_dem) if raw_dem > 0.0 else 1.0
        stockout_freq = float((gdf["lost_sales"] > so_eps).mean()) if n_item_days > 0 else 0.0
        cycle_sl = 1.0 - stockout_freq
        waste_denom = raw_sold + raw_exp
        waste_rate = float(raw_exp / waste_denom) if waste_denom > 0.0 else 0.0

        avg_target = float(gdf["target_inventory"].mean()) if (n_item_days > 0 and "target_inventory" in gdf.columns) else 0.0
        avg_closing = float(gdf["closing_inv"].mean()) if n_item_days > 0 else 0.0
        avg_on_hand = float(gdf["on_hand_before_demand"].mean()) if n_item_days > 0 else 0.0
        avg_in_transit = float(gdf["in_transit_end"].mean()) if n_item_days > 0 else 0.0
        turnover = float(raw_sold / avg_closing) if avg_closing > 0.0 else np.nan

        row: dict[str, Any] = {
            **dict(zip(valid_groups, g_key)),
            "n_items": int(n_items),
            "n_periods": int(n_days),
            "n_item_periods": int(n_item_days),
            "n_days": int(n_days),
            "n_item_days": int(n_item_days),
            "total_demand": tot_demand,
            "total_sold": tot_sold,
            "total_lost_sales": tot_lost,
            "total_ordered": tot_ordered,
            "total_arrivals": tot_arrivals,
            "total_expired": tot_expired,
            "waste_rate": round(waste_rate, 4),
            "fill_rate": round(fill_rate, 4),
            "cycle_service_level": round(cycle_sl, 4),
            "stockout_frequency": round(stockout_freq, 4),
            "avg_target_inventory": round(avg_target, 2),
            "avg_closing_inv": round(avg_closing, 2),
            "avg_on_hand": round(avg_on_hand, 2),
            "avg_in_transit": round(avg_in_transit, 2),
            "inventory_turnover": round(turnover, 4) if np.isfinite(turnover) else np.nan,
        }
        if has_econ:
            rev = float(gdf["revenue"].sum())
            pur = float(gdf["purchase_spend"].sum())
            hld = float(gdf["holding_cost"].sum())
            sht = float(gdf["shortage_cost"].sum())
            spl = float(gdf["spoilage_cost"].sum()) if "spoilage_cost" in gdf.columns else 0.0
            prf = float(gdf["net_profit"].sum())
            row.update({
                "total_revenue": round(rev, 2),
                "total_purchase_cost": round(pur, 2),
                "total_holding_cost": round(hld, 2),
                "total_shortage_cost": round(sht, 2),
                "total_spoilage_cost": round(spl, 2),
                "total_profit": round(prf, 2),
                "profit_margin_pct": round(100.0 * prf / rev, 2) if rev > 0.0 else np.nan,
            })
            if "operational_cost" in gdf.columns:
                cogs = float(gdf["cogs_sold"].sum())
                lmc = float(gdf["lost_margin_cost"].sum())
                und = float(gdf["underage_cost"].sum())
                opc = float(gdf["operational_cost"].sum())
                aprf = float(gdf["accrual_profit"].sum())
                row.update({
                    "total_cogs_sold": round(cogs, 2),
                    "total_lost_margin_cost": round(lmc, 2),
                    "total_underage_cost": round(und, 2),
                    "total_operational_cost": round(opc, 2),
                    "total_accrual_profit": round(aprf, 2),
                    "operational_cost_pct_rev": round(100.0 * opc / rev, 2) if rev > 0.0 else np.nan,
                })
        rows.append(row)

    return pd.DataFrame(rows)


@dataclass
class InventorySimulationResult:
    """
    Container for multi-period inventory simulation outputs and KPIs.

    Attributes
    ----------
    trajectory_df : pd.DataFrame
        Item-by-period simulation log over the scored evaluation window (excluding any
        `warmup_periods` prefix) with columns `opening_inv`, `arrivals`,
        `on_hand_before_demand`, `in_transit_before_order`, `inventory_position`,
        `target_inventory`, `order_placed`, `lead_time_drawn`, `demand`, `sold`,
        `lost_sales`, `closing_inv`, `in_transit_end` (and financial columns when
        prices/costs are provided).
    summary_df : pd.DataFrame
        Single-row overall KPI summary across all simulated items and scored evaluation periods.
    item_summary_df : pd.DataFrame
        Per-item KPI breakdown grouped by `item_id_cols` over the scored evaluation periods.
    group_summary_df : pd.DataFrame | None
        Optional KPI breakdown grouped by user-specified `group_cols` (e.g., `store_id` or `cat_id`).
    mc_summary_df : pd.DataFrame | None
        Optional Monte Carlo summary table (`mean`, `std`, `p05`, `p95`) when `n_mc_simulations > 1`.
    warmup_trajectory_df : pd.DataFrame | None
        Optional item-by-period simulation log for the excluded transient burn-in window when
        `warmup_periods > 0`.
    warmup_periods : int
        Number of transient warm-up periods excluded prior to the scored evaluation window.
    """
    trajectory_df: pd.DataFrame
    summary_df: pd.DataFrame
    item_summary_df: pd.DataFrame
    group_summary_df: pd.DataFrame | None = None
    mc_summary_df: pd.DataFrame | None = None
    item_id_cols: list[str] | None = None
    period_col: str = "day"
    warmup_trajectory_df: pd.DataFrame | None = None
    warmup_periods: int = 0
    quantity_dtype: str = "int"

    @property
    def warmup_days(self) -> int:
        """Backward-compatible alias for `warmup_periods`."""
        return self.warmup_periods

    def summarize(self, group_cols: list[str] | None = None) -> pd.DataFrame:
        """Computes simulation KPIs grouped by any subset of columns on `trajectory_df`."""
        return compute_simulation_kpis(
            self.trajectory_df,
            group_cols=group_cols,
            item_id_cols=self.item_id_cols,
            period_col=self.period_col,
        )


def _resolve_case_pack_alias(
    order_multiple: int | float | str | None,
    case_pack: int | float | str | None,
) -> int | float | str | None:
    """Resolve ergonomic ``case_pack`` alias alongside ``order_multiple`` without silent conflict."""
    if case_pack is None:
        return order_multiple
    if order_multiple is None:
        return case_pack
    if not isinstance(order_multiple, str) and float(order_multiple) == 0.0:
        return case_pack
    if not isinstance(case_pack, str) and float(case_pack) == 0.0:
        return order_multiple
    if order_multiple == case_pack:
        return case_pack
    raise ValueError(
        f"Conflicting 'case_pack' ({case_pack!r}) and 'order_multiple' ({order_multiple!r}); specify only one."
    )


def _parse_warmup_spec(val: int | str) -> int | str:
    """Validate `warmup_periods` (`int >= 0` or `'auto'`)."""
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm == "auto":
            return "auto"
        raise ValueError(
            f"Unsupported warmup_periods={val!r}. Expected a non-negative integer or 'auto'."
        )
    if isinstance(val, (bool, np.bool_)):
        raise TypeError("'warmup_periods' must be a non-negative integer or 'auto', not bool.")
    ival = int(val)
    if ival < 0:
        raise ValueError("'warmup_periods' ('warmup_days') must be >= 0.")
    return ival


class InventorySimulator:
    """
    Numba-accelerated multi-period inventory replenishment simulator.

    Parameters
    ----------
    lead_time : DiscreteDistribution | dict[Any, DiscreteDistribution] | int
        Store/item lead-time distribution(s) or a fixed integer lead time.
    lead_time_keys : list[str], optional
        Columns mapping each item to its corresponding distribution when `lead_time` is a dict.
    cycle_time : int, default 1
        Review period `R` in periods (orders are placed when `period_idx % cycle_time == 0`).
    lead_time_mode : str, default "sample"
        How lead times are generated on each order period:
        - `"sample"`: drawn stochastically from `lead_time` using `random_seed`.
        - `"mean"`: deterministic rounded expected value `round(E[L])`.
        - `"median"`: deterministic median `L.quantile(0.5)`.
    initial_inventory : str | int | np.ndarray, default "target_period_0"
        Initial on-hand stock at the start of the first simulated period (period 0 of warm-up
        when `warmup_periods > 0`):
        - `"target_period_0"` (or legacy alias `"target_day_0"`): starts at period 0's `target_inventory`.
        - `"zero"` or `int` (e.g. `0`): starts every item at that fixed integer quantity.
        - 1D `np.ndarray`: custom initial inventory per item.
    warmup_periods : int | str, default 0
        Number of leading simulated periods used purely to populate the in-transit pipeline
        and steady-state on-hand inventory before scoring KPIs (`warmup_days` is accepted as a
        backward-compatible keyword alias):
        - `int >= 0` (e.g. `0`, `14`, `24`): fixed number of transient burn-in periods.
        - `"auto"`: automatically sets the transient warm-up length to the worst-case protection
          window `max(lead_time) + cycle_time` across simulated items.
        Warm-up periods are simulated with full replenishment physics and excluded from
        `trajectory_df`, `summary_df`, `item_summary_df`, `group_summary_df`, and `mc_summary_df`
        (saved separately on `warmup_trajectory_df`).
    allow_backlog : bool, default False
        If `False`, unfulfilled demand is lost (standard retail lost-sales assumption).
        If `True`, unfulfilled demand is backordered and fulfilled from future arrivals.
    holding_cost_per_unit : float | str, default 0.0
        Per-period holding cost per unit of closing inventory (or column name in `df`, or
        fraction of `purchase_cost` via `holding_cost_rate`; scaled by `periods_per_day` when
        `holding_cost_rate_unit="day"`).
    holding_cost_rate : float, default 0.0
        If `> 0` and `purchase_cost` is present, holding cost is
        `holding_cost_rate * purchase_cost` per unit of closing inventory per period (or per day
        when `holding_cost_rate_unit="day"`).
    random_seed : int, default 42
        Seed for reproducible lead-time sampling.
    """

    def __init__(
        self,
        lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
        lead_time_keys: list[str] | None = None,
        cycle_time: int = 1,
        lead_time_mode: str = "sample",
        initial_inventory: str | int | float | np.ndarray = "target_period_0",
        warmup_periods: int | str = 0,
        allow_backlog: bool = False,
        holding_cost_per_unit: float | str = 0.0,
        holding_cost_rate: float = 0.0,
        random_seed: int = 42,
        random_state: int | None = None,
        item_id_cols: list[str] | None = None,
        ts_id_cols: list[str] | None = None,
        period_col: str = "day",
        demand_col: str = "target_t_plus_0",
        target_col: str = "target_inventory",
        policy: str | ReplenishmentPolicy = "auto",
        service_level: float | dict[Any, float] | None = 0.95,
        budget: float | dict[Any, float] | None = None,
        group_cols: list[str] | None = None,
        freq: str | Any = "D",
        holding_cost_rate_unit: str = "period",
        quantity_dtype: str = "int",
        min_order_qty: int | float | str = 0,
        order_multiple: int | float | str = 0,
        reorder_point: int | float | str | None = None,
        *,
        moq_mode: str = "top_up",
        case_pack: int | float | str | None = None,
        case_pack_rounding: str = "ceil",
        shelf_life: int | str | None = None,
        shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = "fifo",
        enforce_pipeline_budget: bool | str = "auto",
        warmup_days: int | str | None = None,
    ):
        if cycle_time < 1:
            raise ValueError("'cycle_time' must be >= 1.")
        if lead_time_mode not in ("sample", "mean", "median"):
            raise ValueError("'lead_time_mode' must be 'sample', 'mean', or 'median'.")
        q_norm = str(quantity_dtype).strip().lower()
        if q_norm not in ("int", "int64", "integer", "discrete", "float", "float64", "continuous", "auto"):
            raise ValueError(
                f"Unsupported quantity_dtype={quantity_dtype!r}. Choose from 'int', 'float', or 'auto'."
            )
        _parse_moq_mode(moq_mode)
        _parse_case_pack_rounding(case_pack_rounding)
        resolved_mult = _resolve_case_pack_alias(order_multiple, case_pack)
        resolved_sl_policy = coerce_shelf_life_policy(shelf_life_policy)
        if not isinstance(enforce_pipeline_budget, bool):
            epb_str = str(enforce_pipeline_budget).strip().lower()
            if epb_str not in ("auto", "true", "false", "1", "0", "yes", "no", "on", "off", "none"):
                raise ValueError(
                    f"Unsupported enforce_pipeline_budget={enforce_pipeline_budget!r}. "
                    "Choose from 'auto', True, or False."
                )
        raw_warmup = warmup_days if warmup_days is not None else warmup_periods
        eff_warmup = _parse_warmup_spec(raw_warmup)
        rate_unit_norm = str(holding_cost_rate_unit).strip().lower()
        if rate_unit_norm not in ("period", "day"):
            raise ValueError("'holding_cost_rate_unit' must be 'period' or 'day'.")
        self.granularity = parse_time_granularity(freq)
        self.freq = self.granularity.freq
        self.holding_cost_rate_unit = rate_unit_norm
        self.quantity_dtype = q_norm
        self.min_order_qty = min_order_qty
        self.moq_mode = moq_mode
        self.order_multiple = 0 if resolved_mult is None else resolved_mult
        self.case_pack = self.order_multiple
        self.case_pack_rounding = case_pack_rounding
        self.shelf_life = shelf_life
        self.shelf_life_policy: ShelfLifeDepletionPolicy = resolved_sl_policy
        self.enforce_pipeline_budget = enforce_pipeline_budget
        self.reorder_point = reorder_point
        self.lead_time = lead_time
        self.lead_time_keys = list(lead_time_keys) if lead_time_keys else []
        self.cycle_time = int(cycle_time)
        self.lead_time_mode = lead_time_mode
        self.initial_inventory = initial_inventory
        self.warmup_periods = eff_warmup
        self.warmup_days = eff_warmup
        self.allow_backlog = bool(allow_backlog)
        if isinstance(holding_cost_per_unit, str):
            col_hc = holding_cost_per_unit.strip()
            if not col_hc:
                raise ValueError("'holding_cost_per_unit' column name cannot be empty.")
            self.holding_cost_per_unit: float | str = col_hc
        else:
            self.holding_cost_per_unit = float(holding_cost_per_unit)
        self.holding_cost_rate = float(holding_cost_rate)
        self.random_seed = int(random_state if random_state is not None else random_seed)
        self.default_item_id_cols = list(item_id_cols or ts_id_cols) if (item_id_cols or ts_id_cols) else None
        self.default_period_col = period_col
        self.default_demand_col = demand_col
        self.default_target_col = target_col
        self.default_policy: str | ReplenishmentPolicy = policy
        self.default_service_level = service_level
        self.default_budget = budget
        self.default_group_cols = list(group_cols) if group_cols else None

    def _prepare_lead_time_lookup(
        self,
        items_df: pd.DataFrame,
    ) -> tuple[NumbaList, np.ndarray, np.ndarray, np.ndarray]:
        """
        Packs the lead-time distribution(s) into Numba-compatible arrays `(pmfs, mins, bin_sizes)`
        and an integer index array `item_lt_idx` mapping each item `0 .. n_items-1` to its
        corresponding lead-time distribution.

        Why it is needed
        ----------------
        Numba `@njit` kernels cannot access Python dictionaries of `DiscreteDistribution`
        objects directly. Packing the unique lead-time PMFs into a `NumbaList` and resolving
        each item's dictionary key once into `item_lt_idx[i]` lets `_sample_lead_times_numba`
        and `_simulate_inventory_mc_numba` index lead-time distributions in `O(1)` time.
        """
        pmfs = NumbaList()
        mins_list: list[int] = []
        bins_list: list[int] = []

        if isinstance(self.lead_time, (int, np.integer)):
            pmfs.append(np.ones(1, dtype=np.float64))
            mins_list.append(int(self.lead_time))
            bins_list.append(1)
            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
        elif isinstance(self.lead_time, DiscreteDistribution) or not self.lead_time_keys:
            d = (
                self.lead_time
                if isinstance(self.lead_time, DiscreteDistribution)
                else next(iter(self.lead_time.values()))
            )
            pmfs.append(np.ascontiguousarray(d.pmf, dtype=np.float64))
            mins_list.append(int(d.min))
            bins_list.append(int(d.bin_size))
            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
        else:
            key_to_idx: dict[Any, int] = {}
            for k, d in self.lead_time.items():
                idx = len(mins_list)
                key_to_idx[k] = idx
                key_to_idx[str(k)] = idx
                pmfs.append(np.ascontiguousarray(d.pmf, dtype=np.float64))
                mins_list.append(int(d.min))
                bins_list.append(int(d.bin_size))

            item_lt_idx = np.zeros(len(items_df), dtype=np.int64)
            if len(self.lead_time_keys) == 1:
                col = self.lead_time_keys[0]
                for i, val in enumerate(items_df[col].to_numpy()):
                    item_lt_idx[i] = key_to_idx.get(val, key_to_idx.get(str(val), 0))
            else:
                for i, row_vals in enumerate(items_df[self.lead_time_keys].itertuples(index=False, name=None)):
                    item_lt_idx[i] = key_to_idx.get(row_vals, key_to_idx.get(str(row_vals), 0))

        return (
            pmfs,
            np.asarray(mins_list, dtype=np.int64),
            np.asarray(bins_list, dtype=np.int64),
            item_lt_idx,
        )

    _prepare_lead_time_Lookup = _prepare_lead_time_lookup

    def _generate_lead_times_matrix(
        self,
        pmfs: NumbaList,
        mins: np.ndarray,
        bin_sizes: np.ndarray,
        item_lt_idx: np.ndarray,
        n_periods: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generates a ``(n_items, n_periods)`` integer lead-time matrix according to ``lead_time_mode``."""
        n_items = len(item_lt_idx)
        if self.lead_time_mode == "sample":
            u_mat = rng.random((n_items, n_periods), dtype=np.float64)
            return _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_mat)
        if self.lead_time_mode == "median":
            u_mat = np.full((n_items, n_periods), 0.5, dtype=np.float64)
            return _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_mat)
        lt_means = np.empty(len(pmfs), dtype=np.int64)
        for k in range(len(pmfs)):
            p = pmfs[k]
            sup = mins[k] + bin_sizes[k] * np.arange(len(p))
            lt_means[k] = int(np.round(np.dot(sup, p)))
        return np.repeat(lt_means[item_lt_idx][:, None], n_periods, axis=1)

    def _resolve_auto_warmup_periods(
        self,
        pmfs: NumbaList,
        mins: np.ndarray,
        bin_sizes: np.ndarray,
        item_lt_idx: np.ndarray,
    ) -> int:
        """Resolve `warmup_periods='auto'` as `max(lead_time) + cycle_time` across simulated items."""
        if len(item_lt_idx) == 0 or len(pmfs) == 0:
            return int(self.cycle_time)
        used_k = np.unique(item_lt_idx)
        max_lt = 0
        for k in used_k:
            ki = int(k)
            hi = int(mins[ki]) + int(bin_sizes[ki]) * (len(pmfs[ki]) - 1)
            if hi > max_lt:
                max_lt = hi
        return max(0, int(max_lt) + int(self.cycle_time))

    def sample_lead_times(
        self,
        items_or_panel_df: pd.DataFrame,
        n_periods: int | None = None,
        item_id_cols: list[str] | None = None,
        *,
        n_days: int | None = None,
    ) -> np.ndarray:
        """
        Pre-samples a canonical ``(n_items, n_periods)`` integer lead-time matrix sorted by
        ``item_id_cols`` so multiple policies can be simulated under identical item-by-period
        lead-time realizations via ``lead_times=...``.
        """
        eff_periods = int(n_days) if n_days is not None else (int(n_periods) if n_periods is not None else 0)
        if eff_periods < 1:
            raise ValueError("'n_periods' must be >= 1.")
        id_cols = item_id_cols or self.default_item_id_cols
        if id_cols is None:
            id_cols = [c for c in ("store_id", "item_id") if c in items_or_panel_df.columns]
            if not id_cols and "id" in items_or_panel_df.columns:
                id_cols = ["id"]
            if not id_cols:
                raise ValueError("Could not infer 'item_id_cols'; please specify explicitly.")
        meta_cols = list(id_cols)
        for k_col in self.lead_time_keys:
            if k_col not in meta_cols and k_col in items_or_panel_df.columns:
                meta_cols.append(k_col)
        items_df = items_or_panel_df[meta_cols].drop_duplicates(subset=id_cols).copy()
        for c in id_cols:
            if isinstance(items_df[c].dtype, pd.CategoricalDtype):
                items_df[c] = items_df[c].astype(items_df[c].cat.categories.dtype)
        items_df = items_df.sort_values(by=list(id_cols), ignore_index=True)
        pmfs, mins, bin_sizes, item_lt_idx = self._prepare_lead_time_lookup(items_df)
        rng = np.random.default_rng(self.random_seed)
        return self._generate_lead_times_matrix(pmfs, mins, bin_sizes, item_lt_idx, eff_periods, rng)

    @staticmethod
    def _resolve_item_param_vector(
        spec: int | float | str | None,
        items_df: pd.DataFrame,
        np_dtype: Any,
        param_name: str,
        allow_negative: bool = False,
    ) -> tuple[np.ndarray, bool]:
        n_items = len(items_df)
        if spec is None:
            return np.zeros(n_items, dtype=np_dtype), False
        if isinstance(spec, str):
            col = spec.strip()
            if col not in items_df.columns:
                raise ValueError(f"Column {col!r} specified for '{param_name}' was not found on DataFrame.")
            vals = items_df[col].fillna(0.0).to_numpy(dtype=np.float64)
            if not allow_negative and np.any(vals < 0.0):
                raise ValueError(f"'{param_name}' column {col!r} cannot contain negative values.")
            arr = np.rint(vals).astype(np.int64) if np_dtype == np.int64 else vals.astype(np.float64)
            return np.ascontiguousarray(arr), True
        fval = float(spec)
        if not allow_negative and fval < 0.0:
            raise ValueError(f"'{param_name}' must be >= 0, got {spec!r}.")
        sval = int(round(fval)) if np_dtype == np.int64 else fval
        return np.full(n_items, sval, dtype=np_dtype), (allow_negative or fval > 0.0)

    @staticmethod
    def _resolve_shelf_life_vector(
        spec: int | float | str | None,
        items_df: pd.DataFrame,
    ) -> np.ndarray:
        """
        Resolve per-item integer ``shelf_life`` in periods (`0` = non-perishable / infinite shelf life;
        ``>= 1`` = expires after ``L`` periods).
        """
        n_items = len(items_df)
        if spec is None:
            return np.zeros(n_items, dtype=np.int64)
        if isinstance(spec, str):
            col = spec.strip()
            if col not in items_df.columns:
                raise ValueError(f"Column {col!r} specified for 'shelf_life' was not found on DataFrame.")
            raw = pd.to_numeric(items_df[col], errors="coerce").to_numpy(dtype=np.float64)
            out = np.zeros(n_items, dtype=np.int64)
            for idx in range(n_items):
                v = raw[idx]
                if not np.isfinite(v) or v == 0.0:
                    out[idx] = 0
                elif v < 0.0:
                    raise ValueError(f"'shelf_life' column {col!r} cannot contain negative values (got {v}).")
                else:
                    out[idx] = max(1, int(round(v)))
            return out
        fval = float(spec)
        if not np.isfinite(fval) or fval == 0.0:
            return np.zeros(n_items, dtype=np.int64)
        if fval < 0.0:
            raise ValueError(f"'shelf_life' must be >= 1 (or None / 0 / inf for non-perishable), got {spec!r}.")
        return np.full(n_items, max(1, int(round(fval))), dtype=np.int64)

    @staticmethod
    def _prepare_pipeline_budget_inputs(
        df: pd.DataFrame,
        items_df: pd.DataFrame,
        n_periods: int,
        period_col: str,
        nv_group_cols: list[str],
        budget: float | dict[Any, float] | None,
        policy: str | ReplenishmentPolicy,
        enforce_spec: bool | str,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare CSR item-group partitions ``(group_items, group_offsets)``, ``group_budgets``,
        ``cost_mat``, and ``priority_mat`` for pipeline budget enforcement:

            sum_{i in g} purchase_cost[i, t] * (on_hand[i, t] + in_transit[i, t] + q[i, t]) <= budget[g, t]
        """
        n_items = len(items_df)
        eff_budget = budget
        if eff_budget is None and isinstance(policy, NewsvendorPolicy):
            eff_budget = policy.budget

        if eff_budget is None:
            has_finite = False
        elif isinstance(eff_budget, dict):
            has_finite = any(np.isfinite(float(v)) for v in eff_budget.values())
        else:
            has_finite = bool(np.isfinite(float(eff_budget)))

        has_cost = "purchase_cost" in df.columns
        if isinstance(enforce_spec, bool):
            if enforce_spec and not has_finite:
                raise ValueError("enforce_pipeline_budget=True requires a finite 'budget'.")
            if enforce_spec and not has_cost:
                raise ValueError("enforce_pipeline_budget=True requires 'purchase_cost' column on DataFrame.")
            active = enforce_spec
        else:
            mode = str(enforce_spec).strip().lower()
            if mode in ("false", "0", "no", "off", "none"):
                active = False
            elif mode in ("true", "1", "yes", "on"):
                if not has_finite:
                    raise ValueError("enforce_pipeline_budget=True requires a finite 'budget'.")
                if not has_cost:
                    raise ValueError("enforce_pipeline_budget=True requires 'purchase_cost' column on DataFrame.")
                active = True
            else:  # "auto"
                active = bool(has_finite and has_cost)

        if not active or n_items == 0 or n_periods == 0:
            return (
                False,
                np.arange(n_items, dtype=np.int64),
                np.arange(n_items + 1, dtype=np.int64),
                np.empty((0, 0), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
                np.empty((0, 0), dtype=np.float64),
            )

        b_cols = [c for c in nv_group_cols if c != period_col and c in items_df.columns]
        if not b_cols:
            g_items = np.arange(n_items, dtype=np.int64)
            g_offs = np.array([0, n_items], dtype=np.int64)
            b_val = _resolve_group_budget(eff_budget, None, items_df)
            g_budgets = np.full((1, n_periods), float(b_val), dtype=np.float64)
        else:
            grp_indices = list(items_df.groupby(b_cols, observed=True, sort=False).indices.items())
            n_g = len(grp_indices)
            chunks: list[np.ndarray] = []
            g_offs = np.empty(n_g + 1, dtype=np.int64)
            g_offs[0] = 0
            g_budgets = np.empty((n_g, n_periods), dtype=np.float64)
            for g_idx, (g_key, idx_arr) in enumerate(grp_indices):
                arr_i64 = np.asarray(idx_arr, dtype=np.int64)
                chunks.append(arr_i64)
                g_offs[g_idx + 1] = g_offs[g_idx] + len(arr_i64)
                b_val = _resolve_group_budget(eff_budget, g_key, items_df.iloc[arr_i64])
                g_budgets[g_idx, :] = float(b_val)
            g_items = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)

        cost_mat = np.ascontiguousarray(
            df["purchase_cost"].fillna(0.0).to_numpy(dtype=np.float64).reshape(n_items, n_periods)
        )
        if "sell_price" in df.columns:
            sp_mat = df["sell_price"].fillna(0.0).to_numpy(dtype=np.float64).reshape(n_items, n_periods)
            sh_mat = (
                df["shortage_penalty"].fillna(0.0).to_numpy(dtype=np.float64).reshape(n_items, n_periods)
                if "shortage_penalty" in df.columns
                else np.zeros_like(sp_mat)
            )
            priority_mat = np.ascontiguousarray(
                np.maximum(sp_mat - cost_mat + sh_mat, 1e-6) / np.maximum(cost_mat, 1e-12)
            )
        else:
            priority_mat = np.ones((n_items, n_periods), dtype=np.float64)

        return True, np.ascontiguousarray(g_items), np.ascontiguousarray(g_offs), g_budgets, cost_mat, priority_mat

    def run(
        self,
        predictions_df: pd.DataFrame,
        item_id_cols: list[str] | None = None,
        ts_id_cols: list[str] | None = None,
        period_col: str | None = None,
        demand_col: str | None = None,
        target_col: str | None = None,
        policy: str | ReplenishmentPolicy | None = None,
        service_level: float | dict[Any, float] | None = None,
        budget: float | dict[Any, float] | None = None,
        group_cols: list[str] | None = None,
        n_mc_simulations: int = 0,
        quantile_rounding: str | dict[Any, str] | None = None,
        history: pd.DataFrame | None = None,
        kings_window: int = 56,
        kings_method: str = "trailing",
        kings_rounding: str | dict[Any, str] | None = None,
        forecast_cols: list[str] | tuple[str, ...] | None = None,
        forecast_prefix: str = "target_t_plus_",
        forecast_suffix: str = "_mu",
        warmup_periods: int | str | None = None,
        lead_times: np.ndarray | None = None,
        seasonal_period: int | None = None,
        quantity_dtype: str | None = None,
        min_order_qty: int | float | str | None = None,
        order_multiple: int | float | str | None = None,
        reorder_point: int | float | str | None = None,
        *,
        moq_mode: str | None = None,
        case_pack: int | float | str | None = None,
        case_pack_rounding: str | None = None,
        shelf_life: int | str | None = None,
        shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = None,
        enforce_pipeline_budget: bool | str | None = None,
        warmup_days: int | str | None = None,
    ) -> InventorySimulationResult:
        """
        Runs the multi-period inventory simulation over `predictions_df`.

        Step-by-step execution
        ----------------------
        1. Resolves `target_inventory` on `predictions_df` via `resolve_target_inventory`
           and drops the heavy `demand_distribution` object column to save memory.
        2. Sorts `df` into deterministic `(item_id_cols, period_col)` order (pivoting onto
           a balanced `n_items x n_periods` grid if any item-period pairs are missing) and reshapes
           `demand_mat` and `target_mat` into contiguous `(n_items, n_periods)` `int64` matrices.
        3. Initializes `init_oh` (`"target_period_0"`, `"zero"`, scalar `int`, or custom 1D array).
        4. Uses explicit `lead_times` if supplied, or generates the `(n_items, n_periods)` matrix
           of lead times according to `lead_time_mode` (`"sample"`, `"median"`, or `"mean"`).
        5. Executes `_simulate_inventory_trajectory_numba` across all `n_periods` (warm-up +
           evaluation) and attaches all trajectory state and financial columns.
        6. Slices off any leading `warmup_periods` transient burn-in periods before computing
           `summary_df`, `item_summary_df`, `group_summary_df`, and optional `mc_summary_df`.
        """
        t0 = time.perf_counter()
        item_id_cols = item_id_cols or ts_id_cols or self.default_item_id_cols
        period_col = period_col or self.default_period_col
        demand_col = demand_col or self.default_demand_col
        target_col = target_col or self.default_target_col
        policy = self.default_policy if policy is None else policy
        service_level = self.default_service_level if service_level is None else service_level
        budget = self.default_budget if budget is None else budget
        group_cols = group_cols or self.default_group_cols
        eff_qdtype_spec = self.quantity_dtype if quantity_dtype is None else quantity_dtype
        resolved_qdtype = _resolve_quantity_dtype(
            eff_qdtype_spec,
            predictions_df,
            demand_col=demand_col,
            target_col=target_col,
        )
        np_qdtype = np.float64 if resolved_qdtype == "float" else np.int64
        stockout_eps = 1e-9 if resolved_qdtype == "float" else 0.0
        eff_moq = self.min_order_qty if min_order_qty is None else min_order_qty
        eff_moq_mode_code = _parse_moq_mode(self.moq_mode if moq_mode is None else moq_mode)
        if order_multiple is None and case_pack is None:
            eff_mult: int | float | str = self.order_multiple
        else:
            resolved_run_mult = _resolve_case_pack_alias(order_multiple, case_pack)
            eff_mult = self.order_multiple if resolved_run_mult is None else resolved_run_mult
        eff_pack_round_code = _parse_case_pack_rounding(
            self.case_pack_rounding if case_pack_rounding is None else case_pack_rounding
        )
        eff_shelf_life = self.shelf_life if shelf_life is None else shelf_life
        eff_sl_policy = (
            self.shelf_life_policy if shelf_life_policy is None else coerce_shelf_life_policy(shelf_life_policy)
        )
        eff_epb = self.enforce_pipeline_budget if enforce_pipeline_budget is None else enforce_pipeline_budget
        eff_rop = self.reorder_point if reorder_point is None else reorder_point
        eff_warmup_arg = warmup_days if warmup_days is not None else warmup_periods
        warmup_spec = self.warmup_periods if eff_warmup_arg is None else _parse_warmup_spec(eff_warmup_arg)
        if item_id_cols is None:
            item_id_cols = [c for c in ("store_id", "item_id") if c in predictions_df.columns]
            if not item_id_cols and "id" in predictions_df.columns:
                item_id_cols = ["id"]
            if not item_id_cols:
                raise ValueError("Could not infer 'item_id_cols'; please specify explicitly.")

        nv_group_cols = (
            ([item_id_cols[0], period_col] if len(item_id_cols) > 1 else [period_col])
            if (group_cols is None or period_col not in group_cols)
            else group_cols
        )
        df = resolve_target_inventory(
            predictions_df,
            policy=policy,
            service_level=service_level,
            budget=budget,
            target_col=target_col,
            group_cols=nv_group_cols,
            quantile_rounding=quantile_rounding,
            lead_time=self.lead_time,
            lead_time_keys=self.lead_time_keys,
            cycle_time=self.cycle_time,
            history=history,
            ts_id_cols=item_id_cols,
            period_col=period_col,
            kings_window=kings_window,
            kings_method=kings_method,
            kings_rounding=kings_rounding,
            forecast_cols=forecast_cols,
            forecast_prefix=forecast_prefix,
            forecast_suffix=forecast_suffix,
            seasonal_period=seasonal_period,
            freq=self.freq,
            quantity_dtype=resolved_qdtype,
        )
        if "demand_distribution" in df.columns:
            df = df.drop(columns=["demand_distribution"])

        if demand_col not in df.columns:
            if "actual" in df.columns:
                demand_col = "actual"
            else:
                raise ValueError(f"Demand column '{demand_col}' not found in DataFrame.")

        # Sort panel in deterministic canonical (item_id_cols, period_col) order:
        df = df.copy()
        for c in [*item_id_cols, period_col]:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(df[c].cat.categories.dtype)
        df = df.sort_values(by=item_id_cols + [period_col], ignore_index=True)

        periods = sorted(df[period_col].unique())
        n_periods = len(periods)
        item_meta_cols = list(item_id_cols)
        if self.lead_time_keys is not None:
            for k_col in self.lead_time_keys:
                if k_col not in item_meta_cols and k_col in df.columns:
                    item_meta_cols.append(k_col)
        for extra_meta in ("demand_regime", "demand_regime_name", "velocity_tier", "cat_id", "dept_id", "store_id", "state_id"):
            if extra_meta not in item_meta_cols and extra_meta in df.columns:
                item_meta_cols.append(extra_meta)
        for p_spec in (eff_moq, eff_mult, eff_rop, eff_shelf_life):
            if isinstance(p_spec, str) and p_spec.strip() in df.columns and p_spec.strip() not in item_meta_cols:
                item_meta_cols.append(p_spec.strip())
        items_df = df[item_meta_cols].drop_duplicates(subset=item_id_cols).reset_index(drop=True)
        n_items = len(items_df)

        if len(df) != n_items * n_periods:
            # Pivot onto complete balanced (item x period) grid if needed:
            grid = pd.merge(items_df, pd.DataFrame({period_col: periods}), how="cross")
            df = pd.merge(grid, df, on=item_id_cols + [period_col], how="left")
            df = df.sort_values(by=item_id_cols + [period_col], ignore_index=True)

        demand_mat = np.ascontiguousarray(
            df[demand_col].fillna(0).to_numpy(dtype=np_qdtype).reshape(n_items, n_periods)
        )
        target_mat = np.ascontiguousarray(
            df[target_col].fillna(0).to_numpy(dtype=np_qdtype).reshape(n_items, n_periods)
        )

        # Resolve initial on-hand inventory per item:
        if isinstance(self.initial_inventory, str):
            if self.initial_inventory in ("target_period_0", "target_day_0"):
                init_oh = np.ascontiguousarray(target_mat[:, 0], dtype=np_qdtype)
            elif self.initial_inventory == "zero":
                init_oh = np.zeros(n_items, dtype=np_qdtype)
            else:
                raise ValueError(
                    f"Unsupported initial_inventory string '{self.initial_inventory}'. "
                    "Use 'target_period_0' (or 'target_day_0'), 'zero', a scalar, or a 1D array."
                )
        elif isinstance(self.initial_inventory, (int, float, np.integer, np.floating)):
            s_init = int(self.initial_inventory) if np_qdtype == np.int64 else float(self.initial_inventory)
            init_oh = np.full(n_items, s_init, dtype=np_qdtype)
        else:
            init_oh = np.ascontiguousarray(np.asarray(self.initial_inventory, dtype=np_qdtype))
            if len(init_oh) != n_items:
                raise ValueError(f"Expected initial_inventory of length {n_items}, got {len(init_oh)}.")

        moq_vec, _ = self._resolve_item_param_vector(eff_moq, items_df, np_qdtype, "min_order_qty")
        mult_vec, _ = self._resolve_item_param_vector(eff_mult, items_df, np_qdtype, "order_multiple")
        rop_vec, has_rop = self._resolve_item_param_vector(
            eff_rop, items_df, np_qdtype, "reorder_point", allow_negative=True
        )
        if eff_rop is None:
            has_rop = False
        shelf_life_vec = self._resolve_shelf_life_vector(eff_shelf_life, items_df)
        max_shelf_life = int(np.max(shelf_life_vec)) if len(shelf_life_vec) > 0 else 0
        use_custom_sl_policy = max_shelf_life > 0 and not isinstance(eff_sl_policy, FIFODepletionPolicy)

        (
            has_pipe_budget,
            b_group_items,
            b_group_offsets,
            b_group_budgets,
            b_cost_mat,
            b_priority_mat,
        ) = self._prepare_pipeline_budget_inputs(
            df=df,
            items_df=items_df,
            n_periods=n_periods,
            period_col=period_col,
            nv_group_cols=nv_group_cols,
            budget=budget,
            policy=policy,
            enforce_spec=eff_epb,
        )

        pmfs, mins, bin_sizes, item_lt_idx = self._prepare_lead_time_lookup(items_df)
        w_periods = (
            self._resolve_auto_warmup_periods(pmfs, mins, bin_sizes, item_lt_idx)
            if warmup_spec == "auto"
            else int(warmup_spec)
        )
        if n_periods > 0 and w_periods >= n_periods:
            if warmup_spec == "auto":
                raise ValueError(
                    f"warmup_periods='auto' resolved to {w_periods} (max(lead_time) + cycle_time), "
                    f"which must be strictly less than total simulated periods ({n_periods})."
                )
            raise ValueError(
                f"'warmup_periods' ({w_periods}) must be strictly less than total simulated periods ({n_periods})."
            )
        rng = np.random.default_rng(self.random_seed)

        if lead_times is not None:
            lead_times_mat = np.ascontiguousarray(lead_times, dtype=np.int64)
            if lead_times_mat.shape != (n_items, n_periods):
                raise ValueError(
                    f"Expected 'lead_times' of shape ({n_items}, {n_periods}), got {lead_times_mat.shape}."
                )
            # Advance rng identically if n_mc_simulations > 1 is also requested:
            if n_mc_simulations > 1 and self.lead_time_mode == "sample":
                _ = rng.random((n_items, n_periods), dtype=np.float64)
        else:
            lead_times_mat = self._generate_lead_times_matrix(
                pmfs, mins, bin_sizes, item_lt_idx, n_periods, rng
            )

        logger.info(
            "Running Numba inventory simulation for %d items across %d periods (freq=%s, warmup=%d, eval=%d, cycle_time=%d, mode=%s, init=%s)...",
            n_items,
            n_periods,
            self.freq,
            w_periods,
            n_periods - w_periods,
            self.cycle_time,
            "shared_array" if lead_times is not None else self.lead_time_mode,
            self.initial_inventory if not isinstance(self.initial_inventory, np.ndarray) else "custom_array",
        )

        if use_custom_sl_policy:
            (
                opening_inv,
                arrivals_out,
                on_hand_before_demand,
                in_transit_before_order,
                inv_pos_out,
                order_placed,
                sold,
                lost_sales,
                expired_mat,
                closing_inv,
                in_transit_end,
            ) = _simulate_trajectory_custom_shelf_policy(
                demand_mat,
                target_mat,
                lead_times_mat,
                init_oh,
                self.cycle_time,
                self.allow_backlog,
                moq_vec,
                mult_vec,
                rop_vec,
                has_rop,
                eff_moq_mode_code,
                eff_pack_round_code,
                shelf_life_vec,
                max_shelf_life,
                has_pipe_budget,
                b_group_items,
                b_group_offsets,
                b_group_budgets,
                b_cost_mat,
                b_priority_mat,
                stockout_eps,
                eff_sl_policy,
            )
        else:
            (
                opening_inv,
                arrivals_out,
                on_hand_before_demand,
                in_transit_before_order,
                inv_pos_out,
                order_placed,
                sold,
                lost_sales,
                expired_mat,
                closing_inv,
                in_transit_end,
            ) = _simulate_inventory_trajectory_ext_numba(
                demand_mat,
                target_mat,
                lead_times_mat,
                init_oh,
                self.cycle_time,
                self.allow_backlog,
                moq_vec,
                mult_vec,
                rop_vec,
                has_rop,
                eff_moq_mode_code,
                eff_pack_round_code,
                shelf_life_vec,
                max_shelf_life,
                has_pipe_budget,
                b_group_items,
                b_group_offsets,
                b_group_budgets,
                b_cost_mat,
                b_priority_mat,
                stockout_eps,
            )

        df["opening_inv"] = opening_inv.ravel()
        df["arrivals"] = arrivals_out.ravel()
        df["on_hand_before_demand"] = on_hand_before_demand.ravel()
        df["in_transit_before_order"] = in_transit_before_order.ravel()
        df["inventory_position"] = inv_pos_out.ravel()
        df["target_inventory"] = target_mat.ravel()
        df["order_placed"] = order_placed.ravel()
        df["lead_time_drawn"] = lead_times_mat.ravel()
        df["demand"] = demand_mat.ravel()
        df["sold"] = sold.ravel()
        df["lost_sales"] = lost_sales.ravel()
        df["expired"] = expired_mat.ravel()
        df["closing_inv"] = closing_inv.ravel()
        df["in_transit_end"] = in_transit_end.ravel()

        # Compute economic P&L columns when price/cost/holding inputs exist:
        has_price = "sell_price" in df.columns
        has_cost = "purchase_cost" in df.columns
        has_custom_hc_col = isinstance(self.holding_cost_per_unit, str)
        if has_custom_hc_col and self.holding_cost_per_unit not in df.columns:
            raise ValueError(
                f"Holding cost column {self.holding_cost_per_unit!r} specified in "
                "'holding_cost_per_unit' was not found in DataFrame."
            )
        has_any_econ = (
            has_price
            or has_cost
            or has_custom_hc_col
            or "unit_holding_cost" in df.columns
            or "holding_cost" in df.columns
            or "shortage_penalty" in df.columns
            or (not has_custom_hc_col and float(self.holding_cost_per_unit) > 0.0)
        )
        if has_any_econ:
            sell_p = df["sell_price"].fillna(0.0).to_numpy(dtype=np.float64) if has_price else np.zeros(len(df))
            purch_c = df["purchase_cost"].fillna(0.0).to_numpy(dtype=np.float64) if has_cost else np.zeros(len(df))
            short_p = (
                df["shortage_penalty"].fillna(0.0).to_numpy(dtype=np.float64)
                if "shortage_penalty" in df.columns
                else np.zeros(len(df))
            )
            rate_scale = (
                (1.0 / self.granularity.periods_per_day)
                if (self.holding_cost_rate_unit == "day" and not self.granularity.is_step)
                else 1.0
            )
            if has_custom_hc_col:
                unit_hold = df[str(self.holding_cost_per_unit)].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif "unit_holding_cost" in df.columns:
                unit_hold = df["unit_holding_cost"].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif "holding_cost" in df.columns:
                unit_hold = df["holding_cost"].fillna(0.0).to_numpy(dtype=np.float64) * rate_scale
            elif self.holding_cost_rate > 0.0 and has_cost:
                unit_hold = (self.holding_cost_rate * rate_scale) * purch_c
            else:
                unit_hold = np.full(len(df), float(self.holding_cost_per_unit) * rate_scale, dtype=np.float64)

            sold_f = df["sold"].to_numpy(dtype=np.float64)
            lost_f = df["lost_sales"].to_numpy(dtype=np.float64)
            ord_f = df["order_placed"].to_numpy(dtype=np.float64)
            exp_f = df["expired"].to_numpy(dtype=np.float64)
            close_f = df["closing_inv"].to_numpy(dtype=np.float64)
            salv_v = (
                df["salvage_value"].fillna(0.0).to_numpy(dtype=np.float64)
                if "salvage_value" in df.columns
                else np.zeros(len(df), dtype=np.float64)
            )
            if has_cost:
                oh_bd_f = df["on_hand_before_demand"].to_numpy(dtype=np.float64)
                it_end_f = df["in_transit_end"].to_numpy(dtype=np.float64)
                df["pipeline_value"] = np.round((oh_bd_f + it_end_f) * purch_c, 4)

            df["unit_holding_cost"] = np.round(unit_hold, 6)
            df["revenue"] = np.round(sold_f * sell_p, 4)
            df["purchase_spend"] = np.round(ord_f * purch_c, 4)
            df["cogs_sold"] = np.round(sold_f * purch_c, 4)
            df["holding_cost"] = np.round(close_f * unit_hold, 4)
            df["shortage_cost"] = np.round(lost_f * short_p, 4)
            df["spoilage_cost"] = np.round(exp_f * np.maximum(0.0, purch_c - salv_v), 4)
            salvage_rev = np.round(exp_f * salv_v, 4)
            lost_margin = (
                np.zeros(len(df), dtype=np.float64)
                if self.allow_backlog
                else np.round(lost_f * np.maximum(0.0, sell_p - purch_c), 4)
            )
            df["lost_margin_cost"] = lost_margin
            df["underage_cost"] = np.round(lost_margin + df["shortage_cost"].to_numpy(dtype=np.float64), 4)
            df["operational_cost"] = np.round(
                df["holding_cost"].to_numpy(dtype=np.float64)
                + df["underage_cost"].to_numpy(dtype=np.float64)
                + df["spoilage_cost"].to_numpy(dtype=np.float64),
                4,
            )
            df["net_profit"] = np.round(
                df["revenue"] + salvage_rev - df["purchase_spend"] - df["holding_cost"] - df["shortage_cost"], 4
            )
            df["accrual_profit"] = np.round(
                df["revenue"]
                - df["cogs_sold"]
                - df["holding_cost"]
                - df["shortage_cost"]
                - df["spoilage_cost"],
                4,
            )

        if w_periods > 0 and n_periods > 0:
            eval_start_period = periods[w_periods]
            is_warmup_row = (df[period_col] < eval_start_period).to_numpy()
            warmup_df: pd.DataFrame | None = df.loc[is_warmup_row].reset_index(drop=True)
            eval_df = df.loc[~is_warmup_row].reset_index(drop=True)
            d_eval = demand_mat[:, w_periods:]
            s_eval = sold[:, w_periods:]
            l_eval = lost_sales[:, w_periods:]
            o_eval = order_placed[:, w_periods:]
            a_eval = arrivals_out[:, w_periods:]
            t_eval = target_mat[:, w_periods:]
            e_eval = expired_mat[:, w_periods:]
            c_eval = closing_inv[:, w_periods:]
            oh_eval = on_hand_before_demand[:, w_periods:]
            it_eval = in_transit_end[:, w_periods:]
            n_eval_periods = n_periods - w_periods
        else:
            warmup_df = None
            eval_df = df
            d_eval = demand_mat
            s_eval = sold
            l_eval = lost_sales
            o_eval = order_placed
            a_eval = arrivals_out
            t_eval = target_mat
            e_eval = expired_mat
            c_eval = closing_inv
            oh_eval = on_hand_before_demand
            it_eval = in_transit_end
            n_eval_periods = n_periods

        summary_df = compute_simulation_kpis(
            eval_df, group_cols=None, item_id_cols=item_id_cols, period_col=period_col
        )
        # Fast vectorized per-item KPI summary directly from the (n_items, n_eval_periods) trajectory matrices:
        has_econ = all(
            c in eval_df.columns
            for c in ("revenue", "purchase_spend", "holding_cost", "shortage_cost", "net_profit")
        )
        tot_d_item = d_eval.sum(axis=1)
        tot_s_item = s_eval.sum(axis=1)
        tot_l_item = l_eval.sum(axis=1)
        tot_o_item = o_eval.sum(axis=1)
        tot_a_item = a_eval.sum(axis=1)
        tot_e_item = e_eval.sum(axis=1)
        waste_denom_item = tot_s_item.astype(np.float64) + tot_e_item.astype(np.float64)
        waste_item = np.where(waste_denom_item > 0.0, tot_e_item.astype(np.float64) / np.where(waste_denom_item > 0.0, waste_denom_item, 1.0), 0.0)
        fr_item = np.where(tot_d_item > 0, tot_s_item / np.where(tot_d_item > 0, tot_d_item, 1.0), 1.0)
        so_item = (l_eval > stockout_eps).mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        csl_item = 1.0 - so_item
        avg_t_item = t_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_c_item = c_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_oh_item = oh_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        avg_it_item = it_eval.mean(axis=1) if n_eval_periods > 0 else np.zeros(n_items, dtype=np.float64)
        turn_item = np.where(avg_c_item > 0.0, tot_s_item / np.where(avg_c_item > 0.0, avg_c_item, 1.0), np.nan)

        summary_cols_keep = list(
            dict.fromkeys(
                [
                    *item_id_cols,
                    *[
                        c
                        for c in ("demand_regime", "demand_regime_name", "velocity_tier", "cat_id")
                        if c in items_df.columns
                    ],
                ]
            )
        )
        item_summary_df = items_df[summary_cols_keep].copy()
        item_summary_df["n_items"] = 1
        item_summary_df["n_periods"] = int(n_eval_periods)
        item_summary_df["n_item_periods"] = int(n_eval_periods)
        item_summary_df["n_days"] = int(n_eval_periods)
        item_summary_df["n_item_days"] = int(n_eval_periods)
        if resolved_qdtype == "float":
            item_summary_df["total_demand"] = np.round(tot_d_item.astype(np.float64), 4)
            item_summary_df["total_sold"] = np.round(tot_s_item.astype(np.float64), 4)
            item_summary_df["total_lost_sales"] = np.round(tot_l_item.astype(np.float64), 4)
            item_summary_df["total_ordered"] = np.round(tot_o_item.astype(np.float64), 4)
            item_summary_df["total_arrivals"] = np.round(tot_a_item.astype(np.float64), 4)
            item_summary_df["total_expired"] = np.round(tot_e_item.astype(np.float64), 4)
        else:
            item_summary_df["total_demand"] = tot_d_item.astype(np.int64)
            item_summary_df["total_sold"] = tot_s_item.astype(np.int64)
            item_summary_df["total_lost_sales"] = tot_l_item.astype(np.int64)
            item_summary_df["total_ordered"] = tot_o_item.astype(np.int64)
            item_summary_df["total_arrivals"] = tot_a_item.astype(np.int64)
            item_summary_df["total_expired"] = tot_e_item.astype(np.int64)
        item_summary_df["waste_rate"] = np.round(waste_item, 4)
        item_summary_df["fill_rate"] = np.round(fr_item, 4)
        item_summary_df["cycle_service_level"] = np.round(csl_item, 4)
        item_summary_df["stockout_frequency"] = np.round(so_item, 4)
        item_summary_df["avg_target_inventory"] = np.round(avg_t_item, 2)
        item_summary_df["avg_closing_inv"] = np.round(avg_c_item, 2)
        item_summary_df["avg_on_hand"] = np.round(avg_oh_item, 2)
        item_summary_df["avg_in_transit"] = np.round(avg_it_item, 2)
        item_summary_df["inventory_turnover"] = np.round(turn_item, 4)
        if has_econ:
            rev_item = eval_df["revenue"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            pur_item = eval_df["purchase_spend"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            hld_item = eval_df["holding_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            sht_item = eval_df["shortage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            spl_item = (
                eval_df["spoilage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                if "spoilage_cost" in eval_df.columns
                else np.zeros(n_items, dtype=np.float64)
            )
            prf_item = eval_df["net_profit"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
            item_summary_df["total_revenue"] = np.round(rev_item, 2)
            item_summary_df["total_purchase_cost"] = np.round(pur_item, 2)
            item_summary_df["total_holding_cost"] = np.round(hld_item, 2)
            item_summary_df["total_shortage_cost"] = np.round(sht_item, 2)
            item_summary_df["total_spoilage_cost"] = np.round(spl_item, 2)
            item_summary_df["total_profit"] = np.round(prf_item, 2)
            item_summary_df["profit_margin_pct"] = np.round(
                np.where(rev_item > 0.0, 100.0 * prf_item / np.where(rev_item > 0.0, rev_item, 1.0), np.nan), 2
            )
            if "operational_cost" in eval_df.columns:
                cogs_item = eval_df["cogs_sold"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                lmc_item = eval_df["lost_margin_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                und_item = eval_df["underage_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                opc_item = eval_df["operational_cost"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                aprf_item = eval_df["accrual_profit"].to_numpy(dtype=np.float64).reshape(n_items, n_eval_periods).sum(axis=1)
                item_summary_df["total_cogs_sold"] = np.round(cogs_item, 2)
                item_summary_df["total_lost_margin_cost"] = np.round(lmc_item, 2)
                item_summary_df["total_underage_cost"] = np.round(und_item, 2)
                item_summary_df["total_operational_cost"] = np.round(opc_item, 2)
                item_summary_df["total_accrual_profit"] = np.round(aprf_item, 2)
        group_summary_df = (
            compute_simulation_kpis(eval_df, group_cols=group_cols, item_id_cols=item_id_cols, period_col=period_col)
            if group_cols
            else None
        )

        mc_summary_df = None
        if n_mc_simulations > 1:
            u_cube = rng.random((int(n_mc_simulations), n_items, n_periods), dtype=np.float64)
            if use_custom_sl_policy:
                n_s = int(n_mc_simulations)
                tot_s = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_l = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_o = np.empty((n_s, n_items), dtype=np_qdtype)
                tot_e = np.empty((n_s, n_items), dtype=np_qdtype)
                sum_c = np.empty((n_s, n_items), dtype=np_qdtype)
                so_periods = np.empty((n_s, n_items), dtype=np.int64)
                for s_idx in range(n_s):
                    lt_sim = _sample_lead_times_numba(pmfs, mins, bin_sizes, item_lt_idx, u_cube[s_idx])
                    (
                        _op,
                        _ar,
                        _ohb,
                        _itb,
                        _ip,
                        o_sim,
                        s_sim,
                        l_sim,
                        e_sim,
                        c_sim,
                        _ite,
                    ) = _simulate_trajectory_custom_shelf_policy(
                        demand_mat,
                        target_mat,
                        lt_sim,
                        init_oh,
                        self.cycle_time,
                        self.allow_backlog,
                        moq_vec,
                        mult_vec,
                        rop_vec,
                        has_rop,
                        eff_moq_mode_code,
                        eff_pack_round_code,
                        shelf_life_vec,
                        max_shelf_life,
                        has_pipe_budget,
                        b_group_items,
                        b_group_offsets,
                        b_group_budgets,
                        b_cost_mat,
                        b_priority_mat,
                        stockout_eps,
                        eff_sl_policy,
                    )
                    tot_s[s_idx] = s_sim[:, w_periods:].sum(axis=1)
                    tot_l[s_idx] = l_sim[:, w_periods:].sum(axis=1)
                    tot_o[s_idx] = o_sim[:, w_periods:].sum(axis=1)
                    tot_e[s_idx] = e_sim[:, w_periods:].sum(axis=1)
                    sum_c[s_idx] = c_sim[:, w_periods:].sum(axis=1)
                    so_periods[s_idx] = (l_sim[:, w_periods:] > stockout_eps).sum(axis=1)
            else:
                tot_s, tot_l, tot_o, tot_e, sum_c, so_periods = _simulate_inventory_mc_ext_numba(
                    demand_mat,
                    target_mat,
                    pmfs,
                    mins,
                    bin_sizes,
                    item_lt_idx,
                    init_oh,
                    u_cube,
                    self.cycle_time,
                    self.allow_backlog,
                    w_periods,
                    moq_vec,
                    mult_vec,
                    rop_vec,
                    has_rop,
                    eff_moq_mode_code,
                    eff_pack_round_code,
                    shelf_life_vec,
                    max_shelf_life,
                    has_pipe_budget,
                    b_group_items,
                    b_group_offsets,
                    b_group_budgets,
                    b_cost_mat,
                    b_priority_mat,
                    stockout_eps,
                )
            total_dem_all = float(d_eval.sum())
            sim_fill_rates = (
                tot_s.sum(axis=1) / total_dem_all
                if total_dem_all > 0.0
                else np.ones(int(n_mc_simulations), dtype=np.float64)
            )
            sim_stockout_freq = so_periods.sum(axis=1) / float(max(1, n_items * n_eval_periods))
            sim_avg_inv = sum_c.sum(axis=1) / float(max(1, n_items * n_eval_periods))
            sim_tot_ordered = tot_o.sum(axis=1)
            sim_tot_expired = tot_e.sum(axis=1)
            mc_metrics = [
                ("fill_rate", sim_fill_rates),
                ("cycle_service_level", 1.0 - sim_stockout_freq),
                ("stockout_frequency", sim_stockout_freq),
                ("avg_closing_inv", sim_avg_inv),
                ("total_ordered", sim_tot_ordered),
                ("total_expired", sim_tot_expired),
            ]
            mc_summary_df = pd.DataFrame({
                "metric": [m_name for m_name, _ in mc_metrics],
                "mean": [float(np.mean(arr)) for _, arr in mc_metrics],
                "std": [float(np.std(arr)) for _, arr in mc_metrics],
                "p05": [float(np.quantile(arr, 0.05)) for _, arr in mc_metrics],
                "p95": [float(np.quantile(arr, 0.95)) for _, arr in mc_metrics],
            })

        logger.info(
            "Inventory simulation finished in %.2fs | Fill Rate=%.2f%%, Stockout Freq=%.2f%%, Avg Closing Inv=%.2f",
            time.perf_counter() - t0,
            100.0 * float(summary_df["fill_rate"].iloc[0]),
            100.0 * float(summary_df["stockout_frequency"].iloc[0]),
            float(summary_df["avg_closing_inv"].iloc[0]),
        )
        return InventorySimulationResult(
            trajectory_df=eval_df,
            summary_df=summary_df,
            item_summary_df=item_summary_df,
            group_summary_df=group_summary_df,
            mc_summary_df=mc_summary_df,
            item_id_cols=item_id_cols,
            period_col=period_col,
            warmup_trajectory_df=warmup_df,
            warmup_periods=w_periods,
            quantity_dtype=resolved_qdtype,
        )


def simulate_inventory(
    predictions_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    policy: str | ReplenishmentPolicy = "auto",
    service_level: float | dict[Any, float] | None = 0.95,
    budget: float | dict[Any, float] | None = None,
    initial_inventory: str | int | float | np.ndarray = "target_period_0",
    warmup_periods: int | str = 0,
    lead_times: np.ndarray | None = None,
    lead_time_mode: str = "sample",
    allow_backlog: bool = False,
    holding_cost_per_unit: float | str = 0.0,
    holding_cost_rate: float = 0.0,
    item_id_cols: list[str] | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    demand_col: str = "target_t_plus_0",
    target_col: str = "target_inventory",
    group_cols: list[str] | None = None,
    n_mc_simulations: int = 0,
    random_seed: int = 42,
    random_state: int | None = None,
    quantile_rounding: str | dict[Any, str] | None = None,
    history: pd.DataFrame | None = None,
    kings_window: int = 56,
    kings_method: str = "trailing",
    kings_rounding: str | dict[Any, str] | None = None,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    freq: str | Any = "D",
    holding_cost_rate_unit: str = "period",
    seasonal_period: int | None = None,
    quantity_dtype: str = "int",
    min_order_qty: int | float | str = 0,
    order_multiple: int | float | str = 0,
    reorder_point: int | float | str | None = None,
    *,
    moq_mode: str = "top_up",
    case_pack: int | float | str | None = None,
    case_pack_rounding: str = "ceil",
    shelf_life: int | str | None = None,
    shelf_life_policy: str | ShelfLifeDepletionPolicy | Callable[[np.ndarray, int | float], int | float] | None = "fifo",
    enforce_pipeline_budget: bool | str = "auto",
    warmup_days: int | str | None = None,
) -> InventorySimulationResult:
    """
    Functional convenience wrapper around `InventorySimulator(...).run(predictions_df, ...)`.

    Accepts either a composable :class:`ReplenishmentPolicy` object (`policy=QuantilePolicy(...)`,
    `policy=ForecastKingsPolicy(...)`, `policy=NewsvendorPolicy(...)`) or a legacy string name,
    and supports both integer (`quantity_dtype="int"`) and continuous (`quantity_dtype="float"`
    or `"auto"`) simulation physics, order-quantity MOQ (`moq_mode`), case packs (`case_pack` /
    `order_multiple`), total pipeline budget enforcement (`enforce_pipeline_budget`), and finite
    shelf life (`shelf_life` with default FIFO depletion and pluggable `shelf_life_policy`).
    """
    eff_warmup = _parse_warmup_spec(warmup_days if warmup_days is not None else warmup_periods)
    simulator = InventorySimulator(
        lead_time=lead_time,
        lead_time_keys=lead_time_keys,
        cycle_time=cycle_time,
        lead_time_mode=lead_time_mode,
        initial_inventory=initial_inventory,
        warmup_periods=eff_warmup,
        allow_backlog=allow_backlog,
        holding_cost_per_unit=holding_cost_per_unit,
        holding_cost_rate=holding_cost_rate,
        random_seed=random_seed,
        random_state=random_state,
        freq=freq,
        holding_cost_rate_unit=holding_cost_rate_unit,
        quantity_dtype=quantity_dtype,
        min_order_qty=min_order_qty,
        order_multiple=order_multiple,
        reorder_point=reorder_point,
        moq_mode=moq_mode,
        case_pack=case_pack,
        case_pack_rounding=case_pack_rounding,
        shelf_life=shelf_life,
        shelf_life_policy=shelf_life_policy,
        enforce_pipeline_budget=enforce_pipeline_budget,
    )
    return simulator.run(
        predictions_df=predictions_df,
        item_id_cols=item_id_cols or ts_id_cols,
        period_col=period_col,
        demand_col=demand_col,
        target_col=target_col,
        policy=policy,
        service_level=service_level,
        budget=budget,
        group_cols=group_cols,
        n_mc_simulations=n_mc_simulations,
        quantile_rounding=quantile_rounding,
        history=history,
        kings_window=kings_window,
        kings_method=kings_method,
        kings_rounding=kings_rounding,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
        warmup_periods=eff_warmup,
        lead_times=lead_times,
        seasonal_period=seasonal_period,
        quantity_dtype=quantity_dtype,
        min_order_qty=min_order_qty,
        order_multiple=order_multiple,
        reorder_point=reorder_point,
        moq_mode=moq_mode,
        case_pack=case_pack,
        case_pack_rounding=case_pack_rounding,
        shelf_life=shelf_life,
        shelf_life_policy=shelf_life_policy,
        enforce_pipeline_budget=enforce_pipeline_budget,
    )
