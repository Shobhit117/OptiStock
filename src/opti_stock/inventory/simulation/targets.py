"""Target inventory resolution (`resolve_target_inventory`) across replenishment policies."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from numba.typed import List as NumbaList

from opti_stock.ddlt import (
    _batch_pmf_quantiles_numba,
    _batch_pmf_quantiles_round_numba,
)
from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.newsvendor import (
    _solve_constrained_newsvendor_df,
    _solve_constrained_newsvendor_kings_df,
    _solve_multi_product_newsvendor,
    _solve_multi_product_newsvendor_kings,
)
from opti_stock.inventory.policies import (
    PolicyContext,
    ReplenishmentPolicy,
    coerce_policy,
)
from opti_stock.inventory.simulation.kings import (
    _compute_historical_demand_moments,
    _lead_time_mean_var_vectors,
    _resolve_per_row_rounding_is_round,
    _resolve_per_row_service_levels,
    _sum_forecast_over_exposure,
)
from opti_stock.time_granularity import parse_time_granularity

logger = logging.getLogger(__name__)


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
    *,
    constraints: dict[str, float | dict[Any, float]] | None = None,
    A: Any = None,
    b: Any = None,
    x_min: Any = None,
    x_max: Any = None,
    case_pack: Any = None,
    shelf_life: Any = None,
    shelf_life_dist_col: str = "shelf_life_distribution",
    clt_threshold: int = 30,
    holding_cost: Any = None,
    opt_method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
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

    use_generalized = (
        constraints is not None
        or A is not None
        or b is not None
        or x_min is not None
        or x_max is not None
        or case_pack is not None
        or shelf_life is not None
        or holding_cost is not None
        or shelf_life_dist_col in out.columns
        or opt_method != "auto"
    )
    if use_generalized:
        return _solve_constrained_newsvendor_df(
            out,
            total_budget=nv_budget,
            constraints=constraints,
            A=A,
            b=b,
            x_min=x_min,
            x_max=x_max,
            case_pack=case_pack,
            shelf_life=shelf_life,
            shelf_life_dist_col=shelf_life_dist_col,
            clt_threshold=clt_threshold,
            holding_cost=holding_cost,
            out_col_name=target_col,
            group_cols=group_cols,
            quantile_rounding=r_norm,
            method=opt_method,
            polish_discrete=polish_discrete,
            raise_on_infeasible=raise_on_infeasible,
        )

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
    constraints: dict[str, float | dict[Any, float]] | None = None,
    A: Any = None,
    b: Any = None,
    x_min: Any = None,
    x_max: Any = None,
    case_pack: Any = None,
    shelf_life: Any = None,
    shelf_life_dist_col: str = "shelf_life_distribution",
    clt_threshold: int = 30,
    holding_cost: Any = None,
    opt_method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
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
    hist_method = "trailing" if kings_method.lower().strip() in ("model", "auto", "oda", "lagrangian", "highs") else kings_method.lower().strip()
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

    use_generalized = (
        constraints is not None
        or A is not None
        or b is not None
        or x_min is not None
        or x_max is not None
        or case_pack is not None
        or shelf_life is not None
        or holding_cost is not None
        or shelf_life_dist_col in out.columns
        or opt_method != "auto"
    )
    if use_generalized:
        return _solve_constrained_newsvendor_kings_df(
            out,
            mu_ddlt=mu_ddlt,
            sigma_king=sigma_king,
            total_budget=nv_budget,
            constraints=constraints,
            A=A,
            b=b,
            x_min=x_min,
            x_max=x_max,
            case_pack=case_pack,
            shelf_life=shelf_life,
            shelf_life_dist_col=shelf_life_dist_col,
            clt_threshold=clt_threshold,
            holding_cost=holding_cost,
            period_mu=mu_d,
            period_std=std_d,
            out_col_name=context.target_col,
            group_cols=context.group_cols,
            rounding=r_norm,
            method=opt_method,
            polish_discrete=polish_discrete,
            raise_on_infeasible=raise_on_infeasible,
        )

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
