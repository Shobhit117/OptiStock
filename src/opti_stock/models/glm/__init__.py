"""
Poisson, Negative Binomial (NB2), and Zero-Hurdle GLM solvers and forecaster (`opti_stock.models.glm`).
"""
from opti_stock.models.glm.fitters import (
    _build_design_matrix,
    _fit_hurdle_binary_stage,
    _fit_hurdle_count_stage,
    _fit_logit_fast,
    _fit_nb2_fast,
    _fit_poisson_fast,
    _fit_standard_count_stage,
    _fit_ztnb2_fast,
    _fit_ztp_fast,
    _prepare_weights,
    train_single_glm,
)
from opti_stock.models.glm.forecaster import (
    GLMForecaster,
    load_glm_model_data,
    predict_glm,
    train_glm,
)
from opti_stock.models.glm.kernels import (
    _digamma_scalar,
    _hurdle_conditional_mean,
    _logit_nll_and_grad_eta,
    _nb2_nll_and_grad_eta,
    _poisson_nll_and_grad_eta,
    _predict_glm_batch_numba,
    _ztnb2_nll_and_grad_eta,
    _ztp_nll_and_grad_eta,
)
from opti_stock.models.glm.model import GLMModel

__all__ = [
    "GLMForecaster",
    "GLMModel",
    "load_glm_model_data",
    "predict_glm",
    "train_glm",
    "train_single_glm",
]
