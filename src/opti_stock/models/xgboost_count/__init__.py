"""
Parametric count and zero-hurdle XGBoost forecasters on CPU & CUDA (`opti_stock.models.xgboost_count`).
"""
from opti_stock.models.xgboost_count.forecaster import (
    XGBoostCountForecaster,
    XGBoostHurdleForecaster,
)
from opti_stock.models.xgboost_count.model import XGBoostCountModel
from opti_stock.models.xgboost_count.stages import (
    DEFAULT_XGBOOST_COUNT_PARAMS,
    SUPPORTED_COUNT_MEAN_OBJECTIVES,
    XGBoostStageBundle,
    _PROB_EPS,
    _compute_binary_base_margin,
    _compute_positive_base_margin,
    _compute_stage_base_margin,
    _fit_binary_margin_calibration,
    _fit_positive_margin_calibration,
    _fit_xgboost_stage,
    _normalize_xgboost_stage_params,
    _predict_xgboost_stage,
    _ztp_cond_mean,
)

__all__ = [
    "DEFAULT_XGBOOST_COUNT_PARAMS",
    "SUPPORTED_COUNT_MEAN_OBJECTIVES",
    "XGBoostCountForecaster",
    "XGBoostCountModel",
    "XGBoostHurdleForecaster",
    "XGBoostStageBundle",
]
