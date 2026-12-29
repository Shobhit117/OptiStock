"""Gaussian / King's multi-constraint newsvendor solver and DataFrame wrapper."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import pandas as pd

from opti_stock.inventory.newsvendor.constrained import (
    _solve_constrained_newsvendor_df,
    solve_constrained_newsvendor,
)
from opti_stock.inventory.newsvendor.gaussian import GaussianDemandDistribution
from opti_stock.inventory.newsvendor.perishable import (
    _resolve_shelf_life_array,
    compute_shelf_life_demand,
)
from opti_stock.inventory.newsvendor.slots import NewsvendorResult


def solve_constrained_newsvendor_kings(
    mu_ddlt: Sequence[float] | np.ndarray,
    sigma_king: Sequence[float] | np.ndarray,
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
    rounding: str = "round",
    method: str = "auto",
    max_breakpoints: int = 48,
    max_iters: int = 200,
    tol: float = 1e-5,
    polish_discrete: bool = True,
    raise_on_infeasible: bool = False,
) -> NewsvendorResult:
    """
    Multi-constraint multi-product newsvendor solver backed by **King's / Forecast-King's
    zero-rectified Gaussian DDLT distributions** ``D_{+,i} = max(0, N(mu_ddlt_i, sigma_king_i^2))``:

        minimize_{x}   sum_{i=1}^N f_i(x_i)
        subject to     A @ x <= b
                       x_min <= x <= x_max

    Because :class:`GaussianDemandDistribution` has an analytically invertible continuous CDF on
    ``(0, +inf)``, ``method="oda"`` (and ``method="auto"`` for ``A >= 0``) executes Perakis,
    Singhvi & Spantidakis (2020) Optimal Distribution Algorithm (ODA) in compiled Numba.
    """
    r_norm = str(rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(f"rounding must be 'ceil', 'round', or 'none', got {rounding!r}.")

    mu_arr = np.ascontiguousarray(mu_ddlt, dtype=np.float64)
    sigma_arr = np.ascontiguousarray(sigma_king, dtype=np.float64)
    if mu_arr.ndim != 1 or sigma_arr.ndim != 1 or len(mu_arr) != len(sigma_arr):
        raise ValueError(
            f"mu_ddlt and sigma_king must be 1D arrays of equal length, got {mu_arr.shape} and {sigma_arr.shape}."
        )
    if np.any(np.isnan(mu_arr)) or np.any(np.isnan(sigma_arr)):
        raise ValueError("mu_ddlt and sigma_king must not contain NaN values.")
    if np.any(mu_arr < 0.0) or np.any(sigma_arr < 0.0):
        raise ValueError("mu_ddlt and sigma_king must be non-negative.")

    gauss_dists = [
        GaussianDemandDistribution(float(mu_arr[i]), float(sigma_arr[i]))
        for i in range(len(mu_arr))
    ]
    eff_case_pack = (1 if (case_pack is None and r_norm != "none") else case_pack)
    return solve_constrained_newsvendor(
        demand_distributions=gauss_dists,
        selling_price=selling_price,
        purchase_cost=purchase_cost,
        shortage_penalty=shortage_penalty,
        salvage_value=salvage_value,
        A=A,
        b=b,
        available_budget=available_budget,
        x_min=x_min,
        x_max=x_max,
        case_pack=eff_case_pack,
        shelf_life_distributions=shelf_life_distributions,
        holding_cost=holding_cost,
        quantile_rounding=r_norm,
        method=method,
        max_breakpoints=max_breakpoints,
        max_iters=max_iters,
        tol=tol,
        polish_discrete=polish_discrete,
        raise_on_infeasible=raise_on_infeasible,
    )

def _solve_constrained_newsvendor_kings_df(
    df: pd.DataFrame,
    mu_ddlt: np.ndarray,
    sigma_king: np.ndarray,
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
    period_mu: np.ndarray | None = None,
    period_std: np.ndarray | None = None,
    out_col_name: str = "target_inventory",
    group_cols: list[str] | None = None,
    rounding: str = "round",
    method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_constrained_newsvendor_kings` supporting per-store/period
    grouping, multi-resource ``constraints``, ``x_min``, ``x_max``, ``case_pack``, ``holding_cost``,
    and ``shelf_life`` perishability.
    """
    mu_arr = np.asarray(mu_ddlt, dtype=np.float64)
    sig_arr = np.asarray(sigma_king, dtype=np.float64)
    work_df = df.copy()
    if shelf_life_dist_col not in work_df.columns and shelf_life is not None:
        try:
            work_df = compute_shelf_life_demand(
                work_df,
                shelf_life=shelf_life,
                clt_threshold=clt_threshold,
                out_col=shelf_life_dist_col,
            )
        except ValueError:
            if period_mu is None or period_std is None:
                raise
            sl_arr = _resolve_shelf_life_array(work_df, shelf_life)
            p_mu = np.asarray(period_mu, dtype=np.float64)
            p_sd = np.asarray(period_std, dtype=np.float64)
            work_df[shelf_life_dist_col] = [
                (
                    GaussianDemandDistribution(
                        max(0.0, float(sl_arr[i]) * float(p_mu[i])),
                        math.sqrt(max(0.0, float(sl_arr[i]))) * max(0.0, float(p_sd[i])),
                    )
                    if sl_arr[i] > 0
                    else None
                )
                for i in range(len(work_df))
            ]

    r_norm = str(rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    eff_cp = (1 if (case_pack is None and r_norm != "none") else case_pack)

    work_df["demand_distribution"] = [
        GaussianDemandDistribution(float(mu_arr[i]), float(sig_arr[i]))
        for i in range(len(work_df))
    ]
    return _solve_constrained_newsvendor_df(
        work_df,
        total_budget=total_budget,
        constraints=constraints,
        A=A,
        b=b,
        x_min=x_min,
        x_max=x_max,
        case_pack=eff_cp,
        shelf_life=None,
        shelf_life_dist_col=shelf_life_dist_col,
        clt_threshold=clt_threshold,
        holding_cost=holding_cost,
        out_col_name=out_col_name,
        group_cols=group_cols,
        quantile_rounding=r_norm,
        method=method,
        polish_discrete=polish_discrete,
        raise_on_infeasible=raise_on_infeasible,
    )
