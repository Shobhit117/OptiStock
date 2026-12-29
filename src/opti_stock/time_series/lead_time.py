"""Lead-time demand dispatch (`compute_lead_time_demand`), distribution dict builder, and legacy GLM shims."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd

from opti_stock.ddlt import DDLTCalculator
from opti_stock.distributions.discrete import DiscreteDistribution, compute_best_fit_distribution

if TYPE_CHECKING:
    from opti_stock.models.base import BaseForecaster, ProbabilisticForecaster
    from opti_stock.models.catboost_quantile import CatBoostQuantileModel
    from opti_stock.models.xgboost_quantile import XGBoostQuantileModel
    from opti_stock.time_series.panel import DiscreteTimeSeries


def train_glm(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str = "nbinom",
    hurdle: bool = False,
) -> tuple[dict, Any]:
    """
    Legacy re-export of :func:`opti_stock.models.glm.train_glm`.

    Prefer importing :class:`GLMForecaster` or :func:`opti_stock.models.glm.train_glm` directly.
    """
    from opti_stock.models.glm import train_glm as _train_glm

    return _train_glm(df, feature_cols, target_col, model_type=model_type, hurdle=hurdle)

def predict_glm(
    model_data: dict[str, Any],
    feature_dict: dict[str, Any] | pd.Series,
) -> tuple[float, float | None]:
    """
    Legacy re-export of :func:`opti_stock.models.glm.predict_glm`.

    Prefer importing :func:`opti_stock.models.glm.predict_glm` (or vectorized
    :meth:`GLMForecaster.predict`) directly.
    """
    from opti_stock.models.glm import predict_glm as _predict_glm

    return _predict_glm(model_data, feature_dict)

def load_glm_model_data(file_name: str | Path) -> pd.DataFrame:
    """
    Legacy re-export of :func:`opti_stock.models.glm.load_glm_model_data`.

    Prefer :func:`load_forecaster` or :func:`opti_stock.models.glm.load_glm_model_data`.
    """
    from opti_stock.models.glm import load_glm_model_data as _load_glm_model_data

    return _load_glm_model_data(file_name)

def compute_lead_time_demand(
    ts: "DiscreteTimeSeries | pd.DataFrame | None",
    model_data: "pd.DataFrame | CatBoostQuantileModel | BaseForecaster",
    lead_time: dict[Any, DiscreteDistribution] | DiscreteDistribution,
    lead_time_keys: list[str] | None,
    cycle_time: int,
    service_levels: pd.DataFrame | None = None,
    model_type: str = "glm",
    return_distribution: bool = False,
    pred_first_period: bool = True,
    period: Any = None,
    df: pd.DataFrame | None = None,
    max_service_level: float | None = None,
    *,
    pred_first_day: bool | None = None,
) -> pd.DataFrame:
    """
    Unified functional dispatcher that computes Demand During Lead Time (DDLT) distributions
    (`return_distribution=True`) or service-level target inventories (`return_distribution=False`).
    """
    from opti_stock.models.base import BaseForecaster, ProbabilisticForecaster

    eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
    if isinstance(model_data, ProbabilisticForecaster):
        return model_data.compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            max_service_level=max_service_level,
        )
    if isinstance(model_data, BaseForecaster):
        raise TypeError(
            f"{type(model_data).__name__} is a PointForecaster "
            f"(representation={model_data.forecast_schema().representation!r}) and does not support "
            "DDLT convolution; pair it with King's formula ('forecast_kings' / 'newsvendor_forecast_kings') "
            "or use a ProbabilisticForecaster."
        )
    if model_type in ("glm", "glm_hurdle", "hurdle_glm"):
        from opti_stock.models.glm import GLMForecaster

        return GLMForecaster(hurdle=(model_type in ("glm_hurdle", "hurdle_glm"))).compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            model=model_data,
            max_service_level=max_service_level,
        )
    if model_type == "catboost":
        from opti_stock.models.catboost_forecaster import CatBoostQuantileForecaster

        return CatBoostQuantileForecaster(quantiles=model_data.quantiles).compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=service_levels is None if return_distribution else return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            model=model_data,
            max_service_level=max_service_level,
        )
    if model_type == "xgboost":
        from opti_stock.models.xgboost_quantile import XGBoostQuantileForecaster

        return XGBoostQuantileForecaster(quantiles=model_data.quantiles).compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=service_levels is None if return_distribution else return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            model=model_data,
            max_service_level=max_service_level,
        )
    if model_type in ("xgboost_count", "xgboost_hurdle"):
        from opti_stock.models.xgboost_count import XGBoostCountForecaster

        return XGBoostCountForecaster(
            distribution=getattr(model_data, "distribution", "nbinom"),
            hurdle=bool(getattr(model_data, "hurdle", model_type == "xgboost_hurdle")),
        ).compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            model=model_data,
            max_service_level=max_service_level,
        )
    if model_type == "catboost_count":
        from opti_stock.models.catboost_count import CatBoostCountForecaster

        return CatBoostCountForecaster(
            distribution=getattr(model_data, "distribution", "nbinom"),
            hurdle=bool(getattr(model_data, "hurdle", False)),
        ).compute_ddlt(
            ts,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            cycle_time=cycle_time,
            service_levels=service_levels,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            df=df,
            period=period,
            model=model_data,
            max_service_level=max_service_level,
        )
    raise ValueError(
        f"Unsupported model type: '{model_type}'. Supported options are "
        "'glm', 'glm_hurdle', 'catboost', 'catboost_count', 'xgboost', 'xgboost_count', 'xgboost_hurdle'."
    )

def compute_distribution_dict(
    df: pd.DataFrame,
    value: str = "lead_time",
    keys: list[str] | None = None,
    method: str = "actual",
) -> tuple[dict[Any, DiscreteDistribution], list[str]]:
    """
    Builds a dictionary mapping group keys (e.g., `store_id` or `(store_id, dept_id)`)
    to empirical or parametric `DiscreteDistribution` objects estimated from `df[value]`.

    What it does
    ------------
    Groups `df` by `keys` (defaulting to all columns except `value`) and fits
    `DiscreteDistribution.from_data(x, method)` on each group's `value` observations.
    Returns `(distr_dict, keys)`.

    Where it is used
    ----------------
    Used in `scripts/run_m5_pipeline.py` and user workflows to construct store-level
    or supplier-level lead-time distribution dictionaries from historical shipment logs
    before calling `forecaster.compute_ddlt(..., lead_time=distr_dict, lead_time_keys=keys)`.
    """
    if keys is None:
        keys = [col for col in df.columns if col != value]
    distr = df.groupby(keys, observed=True)[value].apply(lambda x: DiscreteDistribution.from_data(x, method)).to_dict()
    return distr, keys
