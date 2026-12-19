"""
Forecasting models, typed forecast contracts, and registry-backed persistence (`opti_stock.models`).

Heavy model backends (`glm`, `catboost`, `xgboost`, `router`) are lazily imported via PEP 562
``__getattr__`` so importing ``opti_stock.models.base`` or ``contracts`` remains
instantaneous and dependency-free.
"""
from __future__ import annotations

import importlib
from typing import Any

from opti_stock.models.base import (
    BaseForecaster,
    PointForecaster,
    ProbabilisticForecaster,
    get_forecaster_class,
    register_forecaster,
    registered_forecasters,
)
from opti_stock.models.contracts import (
    ForecastRepresentation,
    ForecastSchema,
    quantile_col_name,
)
from opti_stock.models.io import load_forecaster
from opti_stock.models.metrics import (
    compute_forecasting_metrics,
    evaluate_quantile_forecasts,
)

_LAZY_MODEL_EXPORTS: dict[str, str] = {
    "EmpiricalQuantileForecaster": "baseline",
    "CatBoostCountForecaster": "catboost_count",
    "CatBoostQuantileForecaster": "catboost_forecaster",
    "GLMForecaster": "glm",
    "GLMModel": "glm",
    "load_glm_model_data": "glm",
    "predict_glm": "glm",
    "train_glm": "glm",
    "train_single_glm": "glm",
    "LegacyCatBoostQuantileForecaster": "legacy",
    "LegacyPerHorizonCatBoostForecaster": "legacy",
    "RegimeRouterForecaster": "router",
    "XGBoostCountForecaster": "xgboost_count",
    "XGBoostCountModel": "xgboost_count",
    "XGBoostHurdleForecaster": "xgboost_count",
    "XGBoostMeanForecaster": "xgboost_mean",
    "XGBoostMeanModel": "xgboost_mean",
    "XGBoostQuantileForecaster": "xgboost_quantile",
    "XGBoostQuantileModel": "xgboost_quantile",
}

__all__ = [
    "BaseForecaster",
    "ForecastRepresentation",
    "ForecastSchema",
    "PointForecaster",
    "ProbabilisticForecaster",
    "compute_forecasting_metrics",
    "evaluate_quantile_forecasts",
    "get_forecaster_class",
    "load_forecaster",
    "quantile_col_name",
    "register_forecaster",
    "registered_forecasters",
    *sorted(_LAZY_MODEL_EXPORTS),
]


def __getattr__(name: str) -> Any:
    submod = _LAZY_MODEL_EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f".{submod}", __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_MODEL_EXPORTS))
