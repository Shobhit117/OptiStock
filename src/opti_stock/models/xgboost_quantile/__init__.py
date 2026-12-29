"""
XGBoost multi-quantile regression for GPU/CPU multi-horizon demand forecasting (`opti_stock.models.xgboost_quantile`).
"""
from opti_stock.models.xgboost_quantile.forecaster import XGBoostQuantileForecaster
from opti_stock.models.xgboost_quantile.helpers import (
    DEFAULT_XGBOOST_PARAMS,
    XGBoostBoosterBundle,
    _CUDA_AVAILABLE_CACHE,
    _ROLLING_MEAN_RE,
    _align_categorical_series,
    _compute_base_margin,
    _fit_two_regime_margin_offsets,
    _normalize_xgboost_params,
    _select_anchor_column,
    _weighted_empirical_quantiles,
    is_xgboost_cuda_available,
    predict_xgboost_quantile,
    prepare_xgboost_features,
    resolve_xgboost_device,
    train_xgboost_quantile,
    train_xgboost_quantile_stacked,
)
from opti_stock.models.xgboost_quantile.model import XGBoostQuantileModel

__all__ = [
    "DEFAULT_XGBOOST_PARAMS",
    "XGBoostBoosterBundle",
    "XGBoostQuantileForecaster",
    "XGBoostQuantileModel",
    "is_xgboost_cuda_available",
    "predict_xgboost_quantile",
    "prepare_xgboost_features",
    "resolve_xgboost_device",
    "train_xgboost_quantile",
    "train_xgboost_quantile_stacked",
]
