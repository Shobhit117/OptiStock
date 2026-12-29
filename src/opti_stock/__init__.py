"""
opti_stock
==========

Probabilistic demand forecasting, discrete distribution algebra, and
inventory optimization / simulation.

Subpackages
-----------
- ``opti_stock.distributions`` : discrete & quantile-based predictive distributions
- ``opti_stock.models``        : GLM and CatBoost multi-quantile forecasters
- ``opti_stock.inventory``     : multi-product newsvendor and inventory simulation
- ``opti_stock.time_series``   : panel time-series feature engineering
- ``opti_stock.features``      : calendar sources (Gregorian / Hindu / events), calendar dimension, feature blocks
- ``opti_stock.ddlt``          : Numba kernels and demand-during-lead-time calculator

The most commonly used objects are re-exported lazily at the top level, so
``import opti_stock`` stays cheap (heavy dependencies such as
CatBoost and statsmodels are only imported when first accessed).
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.3.0"

# public name -> defining module (relative to this package)
_LAZY_EXPORTS: dict[str, str] = {
    # distributions
    "DiscreteDistribution": "distributions.discrete",
    "PredictiveDistribution": "distributions.discrete",
    "SUPPORTED_DISTRS": "distributions.discrete",
    "compute_best_fit_distribution": "distributions.discrete",
    "conditional_tail_mean_parametric": "distributions.probability_utils",
    "fit_hurdle_poisson": "distributions.probability_utils",
    "fit_hurdle_nbinom": "distributions.probability_utils",
    "hurdle_poisson_dist": "distributions.probability_utils",
    "hurdle_nbinom_dist": "distributions.probability_utils",
    "ContinuousQuantileDistribution": "distributions.quantile",
    "DEFAULT_QUANTILES": "distributions.quantile",
    "quantiles_to_distribution": "distributions.quantile",
    "quantiles_to_mean": "distributions.quantile",
    "rearrange_quantiles": "distributions.quantile",
    "pinball_loss": "distributions.quantile",
    "quantile_crps": "distributions.quantile",
    # lead-time demand
    "DDLTCalculator": "ddlt",
    "support_tol_for_service_level": "ddlt",
    "TruncatedSupportWarning": "distributions.discrete",
    # time series
    "DiscreteTimeSeries": "time_series",
    "TimeSeriesFeatureSpec": "time_series",
    "TimeGranularity": "time_granularity",
    "parse_time_granularity": "time_granularity",
    "compute_lead_time_demand": "time_series",
    "classify_demand_regimes": "time_series",
    "DEMAND_REGIME_NAMES": "time_series",
    "DEMAND_REGIME_CODES": "time_series",
    "SBC_ADI_THRESHOLD": "time_series",
    "SBC_CV2_THRESHOLD": "time_series",
    # feature engineering (calendars, calendar dimension, feature blocks)
    "GregorianCalendar": "features.calendars.gregorian",
    "HinduCalendar": "features.calendars.hindu",
    "EventCalendar": "features.calendars.events",
    "CalendarDimension": "features.calendar_dimension",
    "CalendarFeatureBlock": "features.blocks",
    "DemandStatsBlock": "features.blocks",
    "AnnualLagBlock": "features.blocks",
    "EventLiftBlock": "features.blocks",
    "HierarchyBlock": "features.blocks",
    "IntradayFeatureBlock": "features.blocks",
    # models & contracts
    "BaseForecaster": "models.base",
    "PointForecaster": "models.base",
    "ProbabilisticForecaster": "models.base",
    "register_forecaster": "models.base",
    "registered_forecasters": "models.base",
    "get_forecaster_class": "models.base",
    "ForecastSchema": "models.contracts",
    "ForecastRepresentation": "models.contracts",
    "quantile_col_name": "models.contracts",
    "GLMForecaster": "models.glm",
    "GLMModel": "models.glm",
    "CatBoostQuantileForecaster": "models.catboost_forecaster",
    "CatBoostCountForecaster": "models.catboost_count",
    "XGBoostCountForecaster": "models.xgboost_count",
    "XGBoostCountModel": "models.xgboost_count",
    "XGBoostHurdleForecaster": "models.xgboost_count",
    "XGBoostMeanForecaster": "models.xgboost_mean",
    "XGBoostMeanModel": "models.xgboost_mean",
    "XGBoostQuantileForecaster": "models.xgboost_quantile",
    "XGBoostQuantileModel": "models.xgboost_quantile",
    "LegacyPerHorizonCatBoostForecaster": "models.legacy",
    "EmpiricalQuantileForecaster": "models.baseline",
    "RegimeRouterForecaster": "models.router",
    "load_forecaster": "models.io",
    "compute_forecasting_metrics": "models.metrics",
    "evaluate_quantile_forecasts": "models.metrics",
    # evaluation
    "evaluate_ddlt_calibration": "evaluation.ddlt_calibration",
    "DDLTCalibrationResult": "evaluation.ddlt_calibration",
    "M5Section": "evaluation.forecast_evaluation",
    "PanelSection": "evaluation.forecast_evaluation",
    "build_m5_sections": "evaluation.forecast_evaluation",
    "build_panel_sections": "evaluation.forecast_evaluation",
    "populate_model_quantiles": "evaluation.forecast_evaluation",
    "evaluate_quantile_wmape": "evaluation.forecast_evaluation",
    "evaluate_wspl": "evaluation.forecast_evaluation",
    "ForecastPITResult": "evaluation.forecast_evaluation",
    "evaluate_forecast_pit": "evaluation.forecast_evaluation",
    "compute_pit_uniformity_metrics": "evaluation.forecast_evaluation",
    # inventory & policies
    "ReplenishmentPolicy": "inventory.policies",
    "PolicyContext": "inventory.policies",
    "PrecomputedPolicy": "inventory.policies",
    "QuantilePolicy": "inventory.policies",
    "KingsPolicy": "inventory.policies",
    "ForecastKingsPolicy": "inventory.policies",
    "NewsvendorPolicy": "inventory.policies",
    "AutoPolicy": "inventory.policies",
    "coerce_policy": "inventory.policies",
    "ShelfLifeDepletionPolicy": "inventory.policies",
    "FIFODepletionPolicy": "inventory.policies",
    "coerce_shelf_life_policy": "inventory.policies",
    "InventorySimulator": "inventory.simulation",
    "InventorySimulationResult": "inventory.simulation",
    "simulate_inventory": "inventory.simulation",
    "resolve_target_inventory": "inventory.simulation",
    "compute_kings_target_inventory": "inventory.simulation",
    "compute_forecast_kings_target_inventory": "inventory.simulation",
    "compute_simulation_kpis": "inventory.simulation",
    "REGIME_ADAPTIVE_ROUNDING": "inventory.simulation",
    "PackedDDLTBundle": "inventory.newsvendor",
    "NewsvendorResult": "inventory.newsvendor",
    "GaussianDemandDistribution": "inventory.newsvendor",
    "build_perishable_mixture_distribution": "inventory.newsvendor",
    "build_shelf_life_distribution": "inventory.newsvendor",
    "compute_shelf_life_demand": "inventory.newsvendor",
    "solve_constrained_newsvendor": "inventory.newsvendor",
    "solve_constrained_newsvendor_kings": "inventory.newsvendor",
    "solve_multi_product_newsvendor": "inventory.newsvendor",
    "solve_multi_product_newsvendor_kings": "inventory.newsvendor",
    "solve_packed_newsvendor_matrix": "inventory.newsvendor",
    "solve_kings_newsvendor_matrix": "inventory.newsvendor",
    "ECONOMIC_SCENARIOS": "inventory.economics",
    "DEFAULT_BUDGET_TIGHTNESS_GRID": "inventory.economics",
    "EconomicScenarioBundle": "inventory.economics",
    "generate_economic_scenario": "inventory.economics",
    "generate_economic_scenario_suite": "inventory.economics",
    "attach_dynamic_economics": "inventory.economics",
    "summarize_economic_scenario": "inventory.economics",
    "validate_economic_dataframe": "inventory.economics",
    # reporting & visualization (svgflow)
    "build_forecast_report": "reporting.builders",
    "build_inventory_policy_report": "reporting.builders",
    "build_newsvendor_report": "reporting.builders",
    "build_pipeline_report": "reporting.builders",
    "build_m5_suite_report": "reporting.builders",
    "generate_experiment_artifacts": "reporting.builders",
    "plot_discrete_distribution": "reporting.charts",
    "build_optistock_pipeline_flow": "reporting.charts",
    # partitioned / out-of-core execution
    "StorageBackend": "partitioned.storage",
    "LocalStorageBackend": "partitioned.storage",
    "register_storage_backend": "partitioned.storage",
    "registered_storage_backends": "partitioned.storage",
    "resolve_storage_backend": "partitioned.storage",
    "HiveDataset": "partitioned.hive",
    "PartitionedWorkspace": "partitioned.workspace",
    "PartitionContext": "partitioned.runner",
    "PartitionResult": "partitioned.runner",
    "PartitionedRunSummary": "partitioned.runner",
    "PartitionedPipelineRunner": "partitioned.runner",
    "shard_partitions": "partitioned.runner",
    # utils
    "setup_logging": "logging_utils",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

