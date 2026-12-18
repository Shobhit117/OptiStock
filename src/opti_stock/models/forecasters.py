"""
Compatibility facade for the modular `opti_stock.models` subpackage (`models/forecasters.py`).

Implementation modules
----------------------
- :mod:`opti_stock.models.contracts`: :class:`ForecastSchema`, :class:`ForecastRepresentation`
- :mod:`opti_stock.models.base`: :class:`BaseForecaster`, :class:`PointForecaster`,
  :class:`ProbabilisticForecaster`, :func:`register_forecaster`
- :mod:`opti_stock.models.metrics`: :func:`compute_forecasting_metrics`,
  :func:`evaluate_quantile_forecasts`
- :mod:`opti_stock.models.glm`: :class:`GLMModel`, :class:`GLMForecaster`,
  compiled count/hurdle solvers, :func:`train_single_glm`, :func:`train_glm`, :func:`predict_glm`
- :mod:`opti_stock.models.catboost_forecaster`: :class:`CatBoostQuantileForecaster`
- :mod:`opti_stock.models.io`: :func:`load_forecaster`
"""
from __future__ import annotations

from opti_stock.models.base import (
    BaseForecaster,
    PointForecaster,
    ProbabilisticForecaster,
    _apply_ddlt_across_groups,
    get_forecaster_class,
    register_forecaster,
    registered_forecasters,
)
from opti_stock.models.catboost_forecaster import CatBoostQuantileForecaster
from opti_stock.models.contracts import (
    ForecastRepresentation,
    ForecastSchema,
    alpha_col_name,
    lambda_col_name,
    mean_col_name,
    pi_col_name,
    quantile_col_name,
)
from opti_stock.models.glm import (
    GLMForecaster,
    GLMModel,
    _fit_hurdle_binary_stage,
    _fit_hurdle_count_stage,
    _fit_logit_fast,
    _fit_nb2_fast,
    _fit_poisson_fast,
    _fit_standard_count_stage,
    _fit_ztnb2_fast,
    _fit_ztp_fast,
    _hurdle_conditional_mean,
    _predict_glm_batch_numba,
    load_glm_model_data,
    predict_glm,
    train_glm,
    train_single_glm,
)
from opti_stock.models.io import load_forecaster
from opti_stock.models.metrics import (
    compute_forecasting_metrics,
    evaluate_quantile_forecasts,
)

__all__ = [
    "BaseForecaster",
    "CatBoostQuantileForecaster",
    "ForecastRepresentation",
    "ForecastSchema",
    "GLMForecaster",
    "GLMModel",
    "PointForecaster",
    "ProbabilisticForecaster",
    "_apply_ddlt_across_groups",
    "_fit_hurdle_binary_stage",
    "_fit_hurdle_count_stage",
    "_fit_logit_fast",
    "_fit_nb2_fast",
    "_fit_poisson_fast",
    "_fit_standard_count_stage",
    "_fit_ztnb2_fast",
    "_fit_ztp_fast",
    "_hurdle_conditional_mean",
    "_predict_glm_batch_numba",
    "alpha_col_name",
    "compute_forecasting_metrics",
    "evaluate_quantile_forecasts",
    "get_forecaster_class",
    "lambda_col_name",
    "load_forecaster",
    "load_glm_model_data",
    "mean_col_name",
    "pi_col_name",
    "predict_glm",
    "quantile_col_name",
    "register_forecaster",
    "registered_forecasters",
    "train_glm",
    "train_single_glm",
]
