"""
CatBoost multi-quantile stacking, GPU ensemble, and model persistence (`opti_stock.models.catboost_quantile`).
"""
from opti_stock.models.catboost_quantile.stacking import (
    DEFAULT_CATBOOST_PARAMS,
    GLOBAL_MODEL_KEY,
    HorizonStackSpec,
    _encode_cat_series_fast,
    _infer_wday_base,
    _is_clean_str_categorical,
    build_stacked_horizon_frame,
    multiquantile_loss,
    prepare_features,
    stacked_fit_valid_indices,
)
from opti_stock.models.catboost_quantile.trainer import (
    CatBoostQuantileModel,
    GPUQuantileEnsemble,
    _fit_gpu_quantile_ensemble,
    _is_gpu_task,
    predict_catboost_quantile,
    train_catboost_quantile,
    train_catboost_quantile_stacked,
)
from opti_stock.models.contracts import quantile_col_name

__all__ = [
    "CatBoostQuantileModel",
    "DEFAULT_CATBOOST_PARAMS",
    "GLOBAL_MODEL_KEY",
    "GPUQuantileEnsemble",
    "HorizonStackSpec",
    "build_stacked_horizon_frame",
    "multiquantile_loss",
    "predict_catboost_quantile",
    "prepare_features",
    "quantile_col_name",
    "stacked_fit_valid_indices",
    "train_catboost_quantile",
    "train_catboost_quantile_stacked",
]
