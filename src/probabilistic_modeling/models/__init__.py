"""Probabilistic forecasters (grouped count GLMs, global multi-horizon CatBoost, SBC regime router, empirical baseline, and legacy models)."""
from probabilistic_modeling.models.forecasters import (
    CatBoostQuantileForecaster,
    GLMForecaster,
    ProbabilisticForecaster,
    compute_forecasting_metrics,
    evaluate_quantile_forecasts,
    load_forecaster,
)
from probabilistic_modeling.models.baseline import EmpiricalQuantileForecaster
from probabilistic_modeling.models.catboost_count import CatBoostCountForecaster
from probabilistic_modeling.models.legacy import (
    LegacyCatBoostQuantileForecaster,
    LegacyPerHorizonCatBoostForecaster,
)
from probabilistic_modeling.models.router import RegimeRouterForecaster
from probabilistic_modeling.models.xgboost_mean import (
    XGBoostMeanForecaster,
    XGBoostMeanModel,
)
from probabilistic_modeling.models.xgboost_quantile import (
    XGBoostQuantileForecaster,
    XGBoostQuantileModel,
)

__all__ = [
    "CatBoostCountForecaster",
    "CatBoostQuantileForecaster",
    "EmpiricalQuantileForecaster",
    "GLMForecaster",
    "LegacyCatBoostQuantileForecaster",
    "LegacyPerHorizonCatBoostForecaster",
    "ProbabilisticForecaster",
    "RegimeRouterForecaster",
    "XGBoostMeanForecaster",
    "XGBoostMeanModel",
    "XGBoostQuantileForecaster",
    "XGBoostQuantileModel",
    "compute_forecasting_metrics",
    "evaluate_quantile_forecasts",
    "load_forecaster",
]
