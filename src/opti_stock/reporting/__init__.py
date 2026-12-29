"""SvgFlow-powered interactive HTML reports, slide presentations, and SVG visualizations for OptiStock."""
from __future__ import annotations

from opti_stock.reporting.builders import (
    build_forecast_report,
    build_inventory_policy_report,
    build_m5_suite_report,
    build_newsvendor_report,
    build_pipeline_report,
    generate_experiment_artifacts,
)
from opti_stock.reporting.charts import (
    build_iso_service_heatmap,
    build_newsvendor_savings_ecdf,
    build_newsvendor_savings_heatmap,
    build_newsvendor_savings_raincloud,
    build_optistock_pipeline_flow,
    build_pareto_frontier_figure,
    build_stacked_cost_plot,
    make_calibration_explorer,
    make_iso_service_explorer,
    make_newsvendor_budget_explorer,
    make_newsvendor_sbc_regime_explorer,
    make_newsvendor_stacked_cost_explorer,
    make_pareto_frontier_explorer,
    make_pit_histogram_explorer,
    make_wmape_explorer,
    plot_discrete_distribution,
)

__all__ = [
    "build_forecast_report",
    "build_inventory_policy_report",
    "build_iso_service_heatmap",
    "build_m5_suite_report",
    "build_newsvendor_report",
    "build_newsvendor_savings_ecdf",
    "build_newsvendor_savings_heatmap",
    "build_newsvendor_savings_raincloud",
    "build_optistock_pipeline_flow",
    "build_pareto_frontier_figure",
    "build_pipeline_report",
    "build_stacked_cost_plot",
    "generate_experiment_artifacts",
    "make_calibration_explorer",
    "make_iso_service_explorer",
    "make_newsvendor_budget_explorer",
    "make_newsvendor_sbc_regime_explorer",
    "make_newsvendor_stacked_cost_explorer",
    "make_pareto_frontier_explorer",
    "make_pit_histogram_explorer",
    "make_wmape_explorer",
    "plot_discrete_distribution",
]
