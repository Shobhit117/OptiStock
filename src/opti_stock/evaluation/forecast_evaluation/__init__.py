"""
Forecast evaluation framework: rolling sections, quantile WMAPE, discrete PIT, and WSPL (`opti_stock.evaluation.forecast_evaluation`).
"""
from opti_stock.evaluation.forecast_evaluation.pit import (
    ForecastPITResult,
    _eval_pmf_pit_point,
    _glm_pit_kernel,
    _hurdle_glm_pit_kernel,
    _quantile_pit_kernel,
    compute_pit_uniformity_metrics,
    evaluate_forecast_pit,
)
from opti_stock.evaluation.forecast_evaluation.sections import (
    M5Section,
    PanelSection,
    build_m5_sections,
    build_panel_sections,
)
from opti_stock.evaluation.forecast_evaluation.wmape import (
    _compute_quantile_wmape_row,
    _glm_quantiles_batch_numba,
    _hurdle_glm_quantiles_batch_numba,
    evaluate_quantile_wmape,
    populate_model_quantiles,
)
from opti_stock.evaluation.forecast_evaluation.wspl import (
    _compute_insample_naive_scale_numba,
    evaluate_wspl,
)

__all__ = [
    "ForecastPITResult",
    "M5Section",
    "PanelSection",
    "build_m5_sections",
    "build_panel_sections",
    "compute_pit_uniformity_metrics",
    "evaluate_forecast_pit",
    "evaluate_quantile_wmape",
    "evaluate_wspl",
    "populate_model_quantiles",
]
