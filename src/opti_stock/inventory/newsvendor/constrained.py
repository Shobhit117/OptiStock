"""Public multi-constraint newsvendor solver (`solve_constrained_newsvendor`) and DataFrame wrapper."""
from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from opti_stock.distributions.discrete import DiscreteDistribution, PredictiveDistribution
from opti_stock.inventory.newsvendor.lagrangian_kernels import (
    _bisect_1d_constrained_numba,
    _eval_lagrangian_dual_bound_numba,
    _eval_total_cost_numba,
    _primal_polish_lattice_numba,
    _solve_all_items_penalized_numba,
)
from opti_stock.inventory.newsvendor.milp import (
    _broadcast_1d_param,
    _build_incremental_pwl_model,
    _reconstruct_x_from_deltas,
)
from opti_stock.inventory.newsvendor.oda_kernels import _solve_oda_constrained_numba
from opti_stock.inventory.newsvendor.packed import _resolve_group_budget
from opti_stock.inventory.newsvendor.perishable import compute_shelf_life_demand
from opti_stock.inventory.newsvendor.slots import (
    NewsvendorResult,
    _SLOT_DISCRETE,
    _SLOT_NONE,
    _eval_item_cost_numba,
    _pack_distribution_slots,
)

logger = logging.getLogger(__name__)


def solve_constrained_newsvendor(
    demand_distributions: Sequence[PredictiveDistribution] | pd.Series,
    selling_price: Sequence[float] | np.ndarray | float,
    purchase_cost: Sequence[float] | np.ndarray | float,
    shortage_penalty: Sequence[float] | np.ndarray | float,
    salvage_value: Sequence[float] | np.ndarray | float | None = None,
    *,
    A: np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    available_budget: float | None = None,
    x_min: np.ndarray | Sequence[float] | float | int | None = None,
    x_max: np.ndarray | Sequence[float] | float | int | None = None,
    case_pack: np.ndarray | Sequence[float] | float | int | None = None,
    shelf_life_distributions: Sequence[PredictiveDistribution | tuple[float, float] | None] | pd.Series | None = None,
    holding_cost: Sequence[float] | np.ndarray | float | None = None,
    quantile_rounding: str = "ceil",
    method: str = "auto",
    max_breakpoints: int = 48,
    max_iters: int = 200,
    tol: float = 1e-5,
    polish_discrete: bool = True,
    raise_on_infeasible: bool = False,
) -> NewsvendorResult:
    """
    Standalone & integrated multi-constraint multi-product newsvendor solver:

        minimize_{x}   sum_{i=1}^N f_i(x_i)
        subject to     A @ x <= b
                       x_min <= x <= x_max
                       x_i in {ceil(x_min_i / p_i) * p_i + m * p_i : m in Z_{>= 0}}  (discrete / case-pack mode)

    Per-item objective
    ------------------
    With underage cost ``C_{u,i} = p_i - c_i + b_i`` and salvage write-off ``c_i - v_i > 0``:
    - **Non-perishable** (``shelf_life_distributions[i] is None``):
          f_i(x_i) = C_{u,i} E[(D_i - x_i)^+] + (c_i - v_i + h_i) E[(x_i - D_i)^+]
    - **Perishable** (``shelf_life_distributions[i]`` gives demand ``D_i^{SL}`` over shelf life):
          f_i(x_i) = C_{u,i} E[(D_i - x_i)^+] + h_i E[(x_i - D_i)^+] + (c_i - v_i) E[(x_i - D_i^{SL})^+]

    Solver methods
    --------------
    - ``"auto"`` (default): Upfront ``O(M*N)`` feasibility & unconstrained checks -> 1D Numba
      bisection when ``M == 1, A >= 0`` -> pure Numba Optimal Distribution Algorithm (ODA,
      Perakis, Singhvi & Spantidakis, 2020) via coordinate 1D binary searches with Moreau-Yosida
      smoothing for discrete CDFs when ``M >= 2, A >= 0`` (plus zero-SOS2 HiGHS MILP polish on
      coarse case-pack knapsack gaps or mixed-sign ``A``).
    - ``"oda"`` (alias ``"lagrangian"``): Pure compiled Numba ODA dual coordinate 1D binary search
      + discrete primal lattice polish without invoking HiGHS (requires ``A >= 0``).
    - ``"highs"``: Convex incremental-delta LP/MILP solved directly via HiGHS (zero SOS2 or
      binary variables, with 2-pass coarse-to-unit-step local refinement).
    """
    m_norm = str(method).strip().lower()
    if m_norm == "lagrangian":
        m_norm = "oda"
    if m_norm not in ("auto", "oda", "highs"):
        raise ValueError(f"method must be 'auto', 'oda', 'highs', or 'lagrangian', got {method!r}.")

    r_norm = str(quantile_rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(
            f"quantile_rounding must be 'ceil', 'round', or 'none', got {quantile_rounding!r}."
        )
    if int(max_breakpoints) < 4:
        raise ValueError(f"max_breakpoints must be >= 4, got {max_breakpoints!r}.")

    demand_list = list(demand_distributions)
    n = len(demand_list)

    sp = _broadcast_1d_param(selling_price, n, "selling_price", 1.0)
    pc = _broadcast_1d_param(purchase_cost, n, "purchase_cost", 1.0)
    sh = _broadcast_1d_param(shortage_penalty, n, "shortage_penalty", 0.0)
    sv = _broadcast_1d_param(salvage_value, n, "salvage_value", 0.0)
    hc = _broadcast_1d_param(holding_cost, n, "holding_cost", 0.0)

    if n > 0:
        if np.any(sp <= 0.0):
            raise ValueError("selling_price must be strictly positive.")
        if np.any(pc <= 0.0):
            raise ValueError("purchase_cost must be strictly positive.")
        if np.any(sh < 0.0):
            raise ValueError("shortage_penalty must be non-negative.")
        if np.any(hc < 0.0):
            raise ValueError("holding_cost must be non-negative.")
        if np.any(sv >= pc):
            raise ValueError("salvage_value must be strictly less than purchase_cost.")

    # Normalize linear constraints A @ x <= b:
    A_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    if available_budget is not None:
        bud_f = float(available_budget)
        if math.isnan(bud_f):
            raise ValueError("available_budget must not be NaN.")
        if bud_f < 0.0:
            raise ValueError("available_budget must be non-negative.")
        if not math.isinf(bud_f):
            A_rows.append(pc.copy())
            b_vals.append(bud_f)

    if A is not None or b is not None:
        if A is None or b is None:
            raise ValueError("Both 'A' and 'b' must be provided together when specifying linear constraints.")
        A_arr = np.asarray(A, dtype=np.float64)
        if A_arr.ndim == 1:
            A_arr = A_arr[None, :]
        if A_arr.ndim != 2 or A_arr.shape[1] != n:
            raise ValueError(f"Expected constraint matrix A of shape (M, {n}), got {A_arr.shape}.")
        b_arr = np.atleast_1d(np.asarray(b, dtype=np.float64))
        if b_arr.ndim != 1 or len(b_arr) != A_arr.shape[0]:
            raise ValueError(
                f"Constraint RHS b length mismatch: expected ({A_arr.shape[0]},), got {b_arr.shape}."
            )
        if np.any(np.isnan(A_arr)) or np.any(np.isnan(b_arr)):
            raise ValueError("Constraint matrix A and RHS b must not contain NaN values.")
        if np.any(np.isinf(A_arr)):
            raise ValueError("Constraint matrix A must be finite.")
        for r_idx in range(A_arr.shape[0]):
            A_rows.append(A_arr[r_idx].copy())
            b_vals.append(float(b_arr[r_idx]))

    # Keep all original constraint indices (including +inf rows) for dual/slack reporting, while
    # filtering +inf rows only internally if needed; keeping finite rows directly:
    m_raw = len(b_vals)
    if m_raw == 0:
        A_mat = np.zeros((0, n), dtype=np.float64)
        b_vec = np.zeros(0, dtype=np.float64)
    else:
        A_mat = np.ascontiguousarray(np.vstack(A_rows), dtype=np.float64)
        b_vec = np.ascontiguousarray(np.asarray(b_vals, dtype=np.float64))

    # Box & lattice bounds:
    xmin_raw = _broadcast_1d_param(x_min, n, "x_min", 0.0)
    xmax_raw = _broadcast_1d_param(x_max, n, "x_max", np.inf, allow_inf=True)
    if np.any(xmin_raw < 0.0):
        raise ValueError("x_min must be non-negative.")
    if np.any(xmax_raw < 0.0):
        raise ValueError("x_max must be non-negative.")

    all_primary_discrete = all(isinstance(d, DiscreteDistribution) for d in demand_list)
    has_case_pack = case_pack is not None
    if has_case_pack:
        cp_arr = _broadcast_1d_param(case_pack, n, "case_pack", 1.0)
        if np.any(cp_arr <= 0.0):
            raise ValueError("case_pack values must be strictly positive.")
    else:
        cp_arr = np.ones(n, dtype=np.float64)

    is_lattice = has_case_pack or ((r_norm != "none") and all_primary_discrete)
    return_int_dtype = is_lattice and (r_norm != "none") and bool(
        np.all(np.abs(cp_arr - np.rint(cp_arr)) <= 1e-9)
    )
    if return_int_dtype:
        cp_arr = np.rint(cp_arr).astype(np.float64)

    if is_lattice:
        step_vec = np.ascontiguousarray(cp_arr, dtype=np.float64)
        x_lb = np.ceil((xmin_raw - 1e-12) / step_vec) * step_vec
        x_lb = np.maximum(0.0, x_lb)
        x_ub = np.where(
            np.isfinite(xmax_raw),
            np.floor((xmax_raw + 1e-12) / step_vec) * step_vec,
            np.inf,
        )
    else:
        step_vec = np.zeros(n, dtype=np.float64)
        x_lb = xmin_raw.copy()
        x_ub = xmax_raw.copy()

    def _finish_infeasible(
        msg: str,
        lhs_diag: np.ndarray | None = None,
        method_tag: str = "feasibility_check",
    ) -> NewsvendorResult:
        if raise_on_infeasible:
            raise ValueError(msg)
        if lhs_diag is None:
            lhs_out = np.full(m_raw, np.nan, dtype=np.float64)
            slack_out = np.full(m_raw, np.nan, dtype=np.float64)
            max_v = float("nan")
        else:
            lhs_out = lhs_diag.astype(np.float64)
            slack_out = b_vec - lhs_out
            max_v = float(np.max(np.maximum(0.0, lhs_out - b_vec))) if m_raw > 0 else 0.0
        return NewsvendorResult(
            x=np.full(n, np.nan, dtype=np.float64),
            status="infeasible",
            is_feasible=False,
            expected_cost=float("nan"),
            expected_profit=float("nan"),
            dual_variables=np.zeros(m_raw, dtype=np.float64),
            constraint_lhs=lhs_out,
            constraint_slack=slack_out,
            max_violation=max_v,
            method_used=method_tag,
            message=msg,
        )

    # Check 0: Empty portfolio (N == 0):
    if n == 0:
        if m_raw > 0 and np.any(b_vec < -1e-9):
            bad_m = int(np.argmin(b_vec))
            return _finish_infeasible(
                f"Infeasible empty problem: constraint {bad_m} has negative RHS b={b_vec[bad_m]:.4f} < 0.",
                lhs_diag=np.zeros(m_raw, dtype=np.float64),
            )
        return NewsvendorResult(
            x=np.empty(0, dtype=np.int64 if return_int_dtype else np.float64),
            status="optimal",
            is_feasible=True,
            expected_cost=0.0,
            expected_profit=0.0,
            dual_variables=np.zeros(m_raw, dtype=np.float64),
            constraint_lhs=np.zeros(m_raw, dtype=np.float64),
            constraint_slack=b_vec.copy(),
            max_violation=0.0,
            method_used="unconstrained",
            message="Optimal (empty product portfolio).",
        )

    # Check 1: Box / case-pack lattice bounds x_lb <= x_ub:
    bad_box = np.flatnonzero(x_lb > x_ub + 1e-12)
    if len(bad_box) > 0:
        idx0 = int(bad_box[0])
        return _finish_infeasible(
            f"Infeasible bounds for item {idx0}: effective lower bound {x_lb[idx0]:.4g} "
            f"(from x_min={xmin_raw[idx0]:.4g}, case_pack={cp_arr[idx0]:.4g}) exceeds "
            f"effective upper bound {x_ub[idx0]:.4g} (from x_max={xmax_raw[idx0]:.4g})."
        )

    # Check 2: Upfront O(M*N) row-wise lower-bound capacity check:
    feas_tol_vec = np.where(np.isfinite(b_vec), float(tol) * np.maximum(1.0, np.abs(b_vec)) * 1e-3, 0.0)
    feas_tol_vec = np.maximum(feas_tol_vec, 1e-9)
    if m_raw > 0:
        if np.any(b_vec == -np.inf):
            bad_m = int(np.flatnonzero(b_vec == -np.inf)[0])
            return _finish_infeasible(f"Infeasible: constraint {bad_m} has b = -inf.")
        A_pos = np.maximum(A_mat, 0.0)
        A_neg = np.minimum(A_mat, 0.0)
        with np.errstate(invalid="ignore", over="ignore"):
            neg_contrib = np.where(A_neg < 0.0, A_neg * x_ub[None, :], 0.0)
        min_row_lhs = A_pos @ x_lb + np.sum(neg_contrib, axis=1)
        viol_rows = np.flatnonzero(np.isfinite(b_vec) & (min_row_lhs > b_vec + feas_tol_vec))
        if len(viol_rows) > 0:
            m0 = int(viol_rows[0])
            lhs_at_lb = A_mat @ x_lb
            return _finish_infeasible(
                f"Infeasible: minimum feasible resource usage on constraint {m0} is "
                f"{min_row_lhs[m0]:.4f} > capacity b[{m0}]={b_vec[m0]:.4f} "
                f"(violation={min_row_lhs[m0] - b_vec[m0]:.4f}).",
                lhs_diag=lhs_at_lb,
            )

    # Filter out trivial +inf constraint rows for active optimization, then map duals back:
    active_con_idx = np.flatnonzero(np.isfinite(b_vec)) if m_raw > 0 else np.empty(0, dtype=np.int64)
    A_act = np.ascontiguousarray(A_mat[active_con_idx], dtype=np.float64)
    b_act = np.ascontiguousarray(b_vec[active_con_idx], dtype=np.float64)
    tol_act = np.ascontiguousarray(feas_tol_vec[active_con_idx], dtype=np.float64)
    m_act = len(active_con_idx)

    # Prepare shelf-life distributions & economic coefficients:
    if shelf_life_distributions is None:
        sl_list: list[PredictiveDistribution | tuple[float, float] | None] = [None] * n
    else:
        sl_list = list(shelf_life_distributions)
        if len(sl_list) != n:
            raise ValueError(
                f"shelf_life_distributions length mismatch: expected {n}, got {len(sl_list)}."
            )

    has_sl = np.array([d is not None for d in sl_list], dtype=bool)
    cu_vec = np.ascontiguousarray(sp - pc + sh, dtype=np.float64)
    co_vec = np.ascontiguousarray(np.where(has_sl, hc, (pc - sv) + hc), dtype=np.float64)
    cu_plus_co_vec = np.ascontiguousarray(np.maximum(0.0, cu_vec + co_vec), dtype=np.float64)
    cexp_vec = np.ascontiguousarray(np.where(has_sl, pc - sv, 0.0), dtype=np.float64)
    asymptotic_slopes = -cu_vec + cu_plus_co_vec + cexp_vec

    (
        p_tags, p_means, p_q9995, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin,
        p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
    ) = _pack_distribution_slots(demand_list)
    (
        s_tags, s_means, s_q9995, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin,
        s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    ) = _pack_distribution_slots(sl_list)

    use_round_adj = bool(is_lattice and (r_norm == "round") and np.all(step_vec == 1.0))
    q9995_top = np.maximum(p_q9995, s_q9995)
    search_cap = np.maximum(x_lb + np.maximum(100.0, 20.0 * step_vec), 4.0 * q9995_top + 100.0)
    search_cap = np.where(np.isfinite(x_ub), x_ub, search_cap)
    init_hi = np.minimum(search_cap, np.maximum(x_lb + np.maximum(1.0, step_vec), q9995_top))

    packed_args = (
        cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    )

    def _finalize_optimal(
        x_sol_float: np.ndarray,
        duals_act: np.ndarray,
        method_tag: str,
        msg: str = "Optimal solution found.",
        x_unc_ref: np.ndarray | None = None,
    ) -> NewsvendorResult:
        if is_lattice:
            x_clean = x_lb + np.rint((x_sol_float - x_lb) / step_vec) * step_vec
            x_clean = np.clip(x_clean, x_lb, x_ub)
        else:
            x_clean = np.clip(x_sol_float, x_lb, x_ub)

        total_cost = float(_eval_total_cost_numba(x_clean, *packed_args))
        base_margin = float(np.dot(sp - pc, p_means))
        total_profit = base_margin - total_cost

        full_duals = np.zeros(m_raw, dtype=np.float64)
        clean_act_duals = np.maximum(0.0, duals_act) if m_act > 0 else np.zeros(0, dtype=np.float64)
        if m_act > 0:
            full_duals[active_con_idx] = clean_act_duals

        hi_hint = x_unc_ref if x_unc_ref is not None else init_hi
        if m_act == 0 or not np.any(clean_act_duals > 0.0):
            if not use_round_adj:
                dual_lb = total_cost if method_tag == "unconstrained" else float(
                    _eval_lagrangian_dual_bound_numba(
                        A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                    )
                )
            else:
                dual_lb = float(
                    _eval_lagrangian_dual_bound_numba(
                        A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                    )
                )
        else:
            dual_lb = float(
                _eval_lagrangian_dual_bound_numba(
                    A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                )
            )
        if dual_lb > total_cost:
            dual_lb = total_cost
        opt_gap = max(0.0, total_cost - dual_lb) / max(1.0, abs(total_cost))
        if opt_gap < 1e-12:
            opt_gap = 0.0

        lhs_full = (A_mat @ x_clean) if m_raw > 0 else np.zeros(0, dtype=np.float64)
        slack_full = b_vec - lhs_full
        max_v = float(np.max(np.maximum(0.0, lhs_full[active_con_idx] - b_act))) if m_act > 0 else 0.0
        if max_v <= float(np.max(tol_act)) if m_act > 0 else True:
            if max_v < 1e-12:
                max_v = 0.0

        x_out = np.rint(x_clean).astype(np.int64) if return_int_dtype else x_clean.astype(np.float64)
        return NewsvendorResult(
            x=x_out,
            status="optimal",
            is_feasible=True,
            expected_cost=total_cost,
            expected_profit=total_profit,
            dual_variables=full_duals,
            constraint_lhs=lhs_full,
            constraint_slack=slack_full,
            max_violation=max_v,
            method_used=method_tag,
            message=msg,
            dual_lower_bound=dual_lb,
            optimality_gap=opt_gap,
        )

    # Evaluate unconstrained (box/lattice-constrained, lambda=0) minimizer x_unc:
    zero_gamma = np.zeros(n, dtype=np.float64)
    x_unc = _solve_all_items_penalized_numba(
        zero_gamma, x_lb, x_ub, step_vec, init_hi, search_cap, use_round_adj, *packed_args
    )

    if m_act == 0:
        return _finalize_optimal(x_unc, np.zeros(0, dtype=np.float64), "unconstrained", x_unc_ref=x_unc)

    lhs_unc = A_act @ x_unc
    if np.all(lhs_unc <= b_act + tol_act):
        return _finalize_optimal(
            x_unc,
            np.zeros(m_act, dtype=np.float64),
            "unconstrained",
            msg="Unconstrained newsvendor solution satisfies all capacity constraints.",
            x_unc_ref=x_unc,
        )

    all_nonneg_A = bool(np.all(A_act >= 0.0))
    has_neg_A_per_item = np.any(A_act < 0.0, axis=0)

    if m_norm == "oda" and not all_nonneg_A:
        raise ValueError(
            "ODA dual coordinate bisection requires a non-negative constraint matrix A >= 0; "
            "use method='auto' or method='highs' when A contains negative entries."
        )

    # Fast Path: 1D non-negative constraint (M == 1, A >= 0) in "auto" or "oda" mode
    # (except continuous mode over DiscreteDistribution atoms where LP/ODA gives exact fractional split):
    use_1d_bisect = (
        m_act == 1
        and all_nonneg_A
        and m_norm in ("auto", "oda")
        and (is_lattice or not all_primary_discrete)
    )
    if use_1d_bisect:
        x_1d, lam_1d = _bisect_1d_constrained_numba(
            A_act[0],
            float(b_act[0]),
            x_lb,
            x_ub,
            step_vec,
            x_unc,
            search_cap,
            use_round_adj,
            int(max_iters),
            float(tol),
            *packed_args,
        )
        lam_arr = np.array([lam_1d], dtype=np.float64)
        if is_lattice and polish_discrete:
            x_1d = _primal_polish_lattice_numba(
                x_1d, A_act, b_act, lam_arr, x_lb, x_ub, step_vec, tol_act, True, *packed_args
            )
        return _finalize_optimal(x_1d, lam_arr, "bisection_1d", x_unc_ref=x_unc)

    def _eval_item_cost_py(idx_i: int, x_val: float) -> float:
        return float(_eval_item_cost_numba(idx_i, x_val, *packed_args, use_round_adj))

    disc_kink_steps = np.where(
        (p_tags == _SLOT_DISCRETE)
        & ((s_tags == _SLOT_NONE) | ((s_tags == _SLOT_DISCRETE) & (s_dbin == p_dbin))),
        p_dbin.astype(np.float64),
        0.0,
    )

    # Helper to run zero-SOS2 Incremental-Delta HiGHS LP and/or 2-pass MILP:
    def _run_highs_solver(solve_milp: bool) -> tuple[bool, np.ndarray, np.ndarray, str, str]:
        c_vec, ub_vec, integ, A_csc, b_rhs, item_idx_arr, scale_arr, any_coarse = _build_incremental_pwl_model(
            A=A_act,
            b=b_act,
            x_lb=x_lb,
            x_ub=x_ub,
            step_vec=step_vec,
            x_unc=x_unc,
            q9995_top=q9995_top,
            has_neg_A=has_neg_A_per_item,
            is_lattice=is_lattice,
            max_breakpoints=int(max_breakpoints),
            eval_item_cost_fn=_eval_item_cost_py,
            asymptotic_slopes=asymptotic_slopes,
            disc_kink_steps=disc_kink_steps,
        )
        if len(c_vec) == 0:
            if np.all(b_rhs >= -tol_act):
                return True, x_lb.copy(), np.zeros(m_act, dtype=np.float64), "highs_lp", "Optimal (fixed bounds)."
            return False, x_lb.copy(), np.zeros(m_act, dtype=np.float64), "highs_lp", "Infeasible fixed bounds."

        bounds_lp = list(zip(np.zeros(len(c_vec), dtype=np.float64), ub_vec))
        lp_res = optimize.linprog(
            c=c_vec,
            A_ub=A_csc,
            b_ub=b_rhs,
            bounds=bounds_lp,
            method="highs",
        )
        if not lp_res.success:
            return (
                False,
                x_lb.copy(),
                np.zeros(m_act, dtype=np.float64),
                "highs_lp",
                f"Infeasible linear constraints certified by HiGHS LP ({lp_res.message}).",
            )

        marg = getattr(lp_res.ineqlin, "marginals", None)
        duals = np.maximum(0.0, -np.asarray(marg, dtype=np.float64)) if marg is not None else np.zeros(m_act)
        x_lp = _reconstruct_x_from_deltas(np.asarray(lp_res.x, dtype=np.float64), x_lb, item_idx_arr, scale_arr)

        if not solve_milp:
            if not is_lattice and (bool(np.any(disc_kink_steps <= 0.0)) or any_coarse):
                c2, ub2, _, A2, b2, idx2, sc2, _ = _build_incremental_pwl_model(
                    A=A_act,
                    b=b_act,
                    x_lb=x_lb,
                    x_ub=x_ub,
                    step_vec=step_vec,
                    x_unc=x_unc,
                    q9995_top=q9995_top,
                    has_neg_A=has_neg_A_per_item,
                    is_lattice=False,
                    max_breakpoints=int(max_breakpoints),
                    eval_item_cost_fn=_eval_item_cost_py,
                    asymptotic_slopes=asymptotic_slopes,
                    disc_kink_steps=disc_kink_steps,
                    zoom_centers=x_lp,
                    zoom_radius_steps=16,
                )
                lp2 = optimize.linprog(
                    c=c2,
                    A_ub=A2,
                    b_ub=b2,
                    bounds=list(zip(np.zeros(len(c2)), ub2)),
                    method="highs",
                )
                if lp2.success:
                    x_lp = _reconstruct_x_from_deltas(np.asarray(lp2.x, dtype=np.float64), x_lb, idx2, sc2)
                    m2 = getattr(lp2.ineqlin, "marginals", None)
                    if m2 is not None:
                        duals = np.maximum(0.0, -np.asarray(m2, dtype=np.float64))
            return True, x_lp, duals, "highs_lp", "Optimal LP solution."

        # Scale MIP relative gap for shifted objective F(x) - F(x_lb) while keeping branch-and-bound
        # responsive on large N >= 200 multi-knapsack portfolios:
        milp_opts: dict[str, Any] = {
            "mip_rel_gap": 5e-5 if n <= 150 else 1e-4,
            "time_limit": 15.0,
        }
        milp_con = optimize.LinearConstraint(A_csc, -np.inf, b_rhs)
        milp_bounds = optimize.Bounds(np.zeros(len(c_vec), dtype=np.float64), ub_vec)
        milp_res = optimize.milp(
            c=c_vec,
            integrality=integ,
            bounds=milp_bounds,
            constraints=milp_con,
            options=milp_opts,
        )
        timed_out_1 = int(getattr(milp_res, "status", -1)) == 1
        has_incumbent = (milp_res.x is not None) and (bool(milp_res.success) or timed_out_1)
        if not has_incumbent:
            if timed_out_1 and all_nonneg_A:
                x_milp = x_lb + np.floor((x_lp - x_lb + 1e-9) / step_vec) * step_vec
                x_milp = np.clip(x_milp, x_lb, x_ub)
                x_milp = _primal_polish_lattice_numba(
                    x_milp, A_act, b_act, duals, x_lb, x_ub, step_vec, tol_act, bool(polish_discrete), *packed_args
                )
                return True, x_milp, duals, "highs_milp", "Feasible MILP fallback solution (time limit reached)."
            return (
                False,
                x_lb.copy(),
                duals,
                "highs_milp",
                f"Infeasible integer/case-pack constraints certified by HiGHS MILP ({milp_res.message}).",
            )
        x_milp = _reconstruct_x_from_deltas(np.asarray(milp_res.x, dtype=np.float64), x_lb, item_idx_arr, scale_arr)

        if any_coarse:
            c2, ub2, integ2, A2, b2, idx2, sc2, _ = _build_incremental_pwl_model(
                A=A_act,
                b=b_act,
                x_lb=x_lb,
                x_ub=x_ub,
                step_vec=step_vec,
                x_unc=x_unc,
                q9995_top=q9995_top,
                has_neg_A=has_neg_A_per_item,
                is_lattice=True,
                max_breakpoints=int(max_breakpoints),
                eval_item_cost_fn=_eval_item_cost_py,
                asymptotic_slopes=asymptotic_slopes,
                disc_kink_steps=disc_kink_steps,
                zoom_centers=x_milp,
                zoom_radius_steps=16,
            )
            milp2 = optimize.milp(
                c=c2,
                integrality=integ2,
                bounds=optimize.Bounds(np.zeros(len(c2), dtype=np.float64), ub2),
                constraints=optimize.LinearConstraint(A2, -np.inf, b2),
                options=milp_opts,
            )
            if (milp2.x is not None) and (bool(milp2.success) or int(getattr(milp2, "status", -1)) == 1):
                x_milp = _reconstruct_x_from_deltas(np.asarray(milp2.x, dtype=np.float64), x_lb, idx2, sc2)

        return True, x_milp, duals, "highs_milp", "Optimal MILP solution."

    # Direct HiGHS mode, mixed-sign A, or continuous fractional LP over discrete atoms in "auto":
    if m_norm == "highs" or (not all_nonneg_A) or (m_norm == "auto" and not is_lattice and all_primary_discrete):
        ok, x_h, duals_h, tag_h, msg_h = _run_highs_solver(solve_milp=is_lattice)
        if not ok:
            return _finish_infeasible(msg_h, lhs_diag=A_mat @ x_lb, method_tag=tag_h)
        return _finalize_optimal(x_h, duals_h, tag_h, msg=msg_h, x_unc_ref=x_unc)

    # Pure Compiled Numba ODA (Perakis, Singhvi & Spantidakis, 2020) for A >= 0:
    x_smooth, lam_opt = _solve_oda_constrained_numba(
        A_act,
        b_act,
        x_lb,
        x_ub,
        step_vec,
        x_unc,
        tol_act,
        is_lattice,
        all_primary_discrete,
        use_round_adj,
        int(max_iters),
        float(tol),
        *packed_args,
    )

    if is_lattice:
        # Candidate 1: Guaranteed-feasible lattice floor of smooth ODA iterate + marginal slack fill-in:
        x_floor = x_lb + np.floor((x_smooth - x_lb + 1e-9) / step_vec) * step_vec
        x_floor = np.clip(x_floor, x_lb, np.minimum(x_ub, np.maximum(x_lb, x_unc)))
        x_cand = _primal_polish_lattice_numba(
            x_floor,
            A_act,
            b_act,
            lam_opt,
            x_lb,
            x_ub,
            step_vec,
            tol_act,
            bool(polish_discrete),
            *packed_args,
        )

        # Candidate 2: Exact discrete subproblem minimizer at lam_opt + repair/fill-in:
        gamma_opt = A_act.T @ lam_opt
        x_jump = _solve_all_items_penalized_numba(
            gamma_opt, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj, *packed_args
        )
        x_jump = _primal_polish_lattice_numba(
            x_jump,
            A_act,
            b_act,
            lam_opt,
            x_lb,
            x_ub,
            step_vec,
            tol_act,
            bool(polish_discrete),
            *packed_args,
        )
        if np.all((A_act @ x_jump) <= b_act + tol_act):
            if _eval_total_cost_numba(x_jump, *packed_args) < _eval_total_cost_numba(x_cand, *packed_args) - 1e-12:
                x_cand = x_jump

        res_oda = _finalize_optimal(
            x_cand,
            lam_opt,
            "oda",
            msg="Optimal ODA discrete lattice solution.",
            x_unc_ref=x_unc,
        )

        # On small/medium coarse case-pack instances in "auto" mode where combinatorial knapsack
        # swaps leave an integrality gap > 0.5%, refine via zero-SOS2 HiGHS MILP:
        if m_norm == "auto" and np.any(step_vec > 1.0) and n <= 2000 and res_oda.optimality_gap > 5e-3:
            ok_m, x_m, duals_m, tag_m, msg_m = _run_highs_solver(solve_milp=True)
            if ok_m:
                res_milp = _finalize_optimal(x_m, lam_opt if np.any(lam_opt > 0.0) else duals_m, tag_m, msg=msg_m, x_unc_ref=x_unc)
                if res_milp.expected_cost < res_oda.expected_cost - 1e-9:
                    return res_milp
        return res_oda

    return _finalize_optimal(
        x_smooth,
        lam_opt,
        "oda",
        msg="Optimal ODA continuous solution.",
        x_unc_ref=x_unc,
    )

def _resolve_df_vector_or_scalar(
    sub_df: pd.DataFrame,
    spec: Any,
    full_len: int,
    pos_idx: np.ndarray | None,
    name: str,
) -> Any:
    """Resolve scalar, column-name ``str``, or 1D array specification on ``sub_df``."""
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec not in sub_df.columns:
            raise ValueError(f"{name} column {spec!r} not found in DataFrame.")
        return sub_df[spec].to_numpy(dtype=np.float64)
    if np.ndim(spec) == 0:
        return float(spec)
    arr = np.asarray(spec, dtype=np.float64)
    if len(arr) == len(sub_df):
        return arr
    if pos_idx is not None and len(arr) == full_len:
        return arr[pos_idx]
    raise ValueError(
        f"{name} length mismatch: got {len(arr)}, expected {len(sub_df)} (group size) or {full_len} (DataFrame size)."
    )

def _solve_constrained_newsvendor_df(
    df: pd.DataFrame,
    *,
    total_budget: float | dict[object, float] | None = float("inf"),
    constraints: dict[str, float | dict[object, float]] | None = None,
    A: np.ndarray | Sequence[Sequence[float]] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    x_min: float | int | str | Sequence[float] | np.ndarray | None = None,
    x_max: float | int | str | Sequence[float] | np.ndarray | None = None,
    case_pack: float | int | str | Sequence[float] | np.ndarray | None = None,
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None = None,
    shelf_life_dist_col: str = "shelf_life_distribution",
    clt_threshold: int = 30,
    holding_cost: float | str | Sequence[float] | np.ndarray | None = None,
    out_col_name: str = "target_inventory",
    group_cols: list[str] | None = None,
    quantile_rounding: str = "ceil",
    method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_constrained_newsvendor`, supporting store/period
    grouping, column-mapped multi-resource ``constraints={"volume": 100.0, ...}``, Type-1 MOQ
    floor ``x_min``, ``case_pack``, and ``shelf_life`` perishability.
    """
    work_df = df
    if shelf_life_dist_col not in work_df.columns and shelf_life is not None:
        work_df = compute_shelf_life_demand(
            work_df,
            shelf_life=shelf_life,
            clt_threshold=clt_threshold,
            out_col=shelf_life_dist_col,
        )

    has_salvage = "salvage_value" in work_df.columns
    has_sl_col = shelf_life_dist_col in work_df.columns
    full_len = len(work_df)

    drop_cols = [c for c in ("demand_distribution", shelf_life_dist_col) if c in work_df.columns]
    result_df = work_df.drop(columns=drop_cols).copy()

    def _solve_group(sub: pd.DataFrame, group_key: object, pos_idx: np.ndarray | None) -> NewsvendorResult:
        grp_budget = (
            None
            if total_budget is None
            else _resolve_group_budget(total_budget, group_key, sub)
        )
        A_rows_g: list[np.ndarray] = []
        b_vals_g: list[float] = []
        if constraints:
            for col_name, cap_spec in constraints.items():
                if col_name not in sub.columns:
                    raise ValueError(f"Constraint resource column {col_name!r} not found in DataFrame.")
                cap_val = _resolve_group_budget(cap_spec, group_key, sub)
                A_rows_g.append(sub[col_name].to_numpy(dtype=np.float64))
                b_vals_g.append(float(cap_val))
        if A is not None or b is not None:
            if A is None or b is None:
                raise ValueError("Both 'A' and 'b' must be supplied together.")
            A_raw = np.asarray(A, dtype=np.float64)
            if A_raw.ndim == 1:
                A_raw = A_raw[None, :]
            if A_raw.shape[1] == len(sub):
                A_sub = A_raw
            elif pos_idx is not None and A_raw.shape[1] == full_len:
                A_sub = A_raw[:, pos_idx]
            else:
                raise ValueError(
                    f"Matrix A has {A_raw.shape[1]} columns, expected group size {len(sub)}."
                )
            b_raw = np.atleast_1d(np.asarray(b, dtype=np.float64))
            for r_i in range(A_sub.shape[0]):
                A_rows_g.append(A_sub[r_i])
                b_vals_g.append(float(b_raw[r_i]))

        A_g = np.vstack(A_rows_g) if A_rows_g else None
        b_g = np.asarray(b_vals_g, dtype=np.float64) if b_vals_g else None

        xmin_g = _resolve_df_vector_or_scalar(sub, x_min, full_len, pos_idx, "x_min")
        xmax_g = _resolve_df_vector_or_scalar(sub, x_max, full_len, pos_idx, "x_max")
        cp_g = _resolve_df_vector_or_scalar(sub, case_pack, full_len, pos_idx, "case_pack")
        hc_g = _resolve_df_vector_or_scalar(sub, holding_cost, full_len, pos_idx, "holding_cost")
        if hc_g is None and "unit_holding_cost" in sub.columns:
            hc_g = sub["unit_holding_cost"].to_numpy(dtype=np.float64)

        res = solve_constrained_newsvendor(
            demand_distributions=sub["demand_distribution"],
            selling_price=sub["sell_price"].to_numpy(dtype=np.float64),
            purchase_cost=sub["purchase_cost"].to_numpy(dtype=np.float64),
            shortage_penalty=sub["shortage_penalty"].to_numpy(dtype=np.float64),
            salvage_value=sub["salvage_value"].to_numpy(dtype=np.float64) if has_salvage else None,
            A=A_g,
            b=b_g,
            available_budget=grp_budget,
            x_min=xmin_g,
            x_max=xmax_g,
            case_pack=cp_g,
            shelf_life_distributions=sub[shelf_life_dist_col] if has_sl_col else None,
            holding_cost=hc_g,
            quantile_rounding=quantile_rounding,
            method=method,
            polish_discrete=polish_discrete,
            raise_on_infeasible=False,
        )
        if not res.is_feasible and raise_on_infeasible:
            prefix = f"Group {group_key!r}: " if group_key is not None else ""
            raise ValueError(f"{prefix}{res.message}")
        return res

    has_dict_cap = isinstance(total_budget, dict) or any(
        isinstance(v, dict) for v in (constraints or {}).values()
    )
    if group_cols is not None:
        valid_group_cols = [c for c in group_cols if c in work_df.columns]
        if valid_group_cols and (
            work_df[valid_group_cols].drop_duplicates().shape[0] > 1 or has_dict_cap
        ):
            pos_df = work_df[valid_group_cols].reset_index(drop=True)
            groups = list(pos_df.groupby(valid_group_cols, observed=True).indices.items())
            group_results: dict[object, NewsvendorResult] = {}
            out_chunks: list[tuple[np.ndarray, np.ndarray]] = []
            any_float = False
            for group_key, pos_idx in groups:
                sub = work_df.iloc[pos_idx]
                res_g = _solve_group(sub, group_key, pos_idx)
                group_results[group_key] = res_g
                if res_g.x.dtype.kind == "f":
                    any_float = True
                out_chunks.append((pos_idx, res_g.x))

            out_arr = np.empty(full_len, dtype=np.float64 if any_float else np.int64)
            for pos_idx, x_g in out_chunks:
                out_arr[pos_idx] = x_g
            result_df[out_col_name] = out_arr
            result_df.attrs["newsvendor_results"] = group_results
            return result_df

    res_single = _solve_group(work_df, None, None)
    result_df[out_col_name] = res_single.x
    result_df.attrs["newsvendor_result"] = res_single
    return result_df
