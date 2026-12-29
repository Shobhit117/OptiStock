"""
Panel time-series construction, leak-free feature engineering, SBC regimes, and DDLT dispatch (`opti_stock.time_series`).
"""
from opti_stock.time_series.feature_spec import (
    CalendarFeatureSpec,
    ExternalFeatureSpec,
    TimeSeriesFeatureSpec,
    _parse_serialized_dict,
)
from opti_stock.time_series.lead_time import (
    compute_distribution_dict,
    compute_lead_time_demand,
    load_glm_model_data,
    predict_glm,
    train_glm,
)
from opti_stock.time_series.panel import DiscreteTimeSeries
from opti_stock.time_series.regimes import (
    DEMAND_REGIME_CODES,
    DEMAND_REGIME_NAMES,
    SBC_ADI_THRESHOLD,
    SBC_CV2_THRESHOLD,
    _aggregate_subdaily_to_daily,
    classify_demand_regimes,
)

__all__ = [
    "CalendarFeatureSpec",
    "DEMAND_REGIME_CODES",
    "DEMAND_REGIME_NAMES",
    "DiscreteTimeSeries",
    "ExternalFeatureSpec",
    "SBC_ADI_THRESHOLD",
    "SBC_CV2_THRESHOLD",
    "TimeSeriesFeatureSpec",
    "classify_demand_regimes",
    "compute_distribution_dict",
    "compute_lead_time_demand",
    "load_glm_model_data",
    "predict_glm",
    "train_glm",
]
