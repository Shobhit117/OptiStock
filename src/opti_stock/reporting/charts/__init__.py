"""Reusable SvgFlow charts and interactive explorers (`opti_stock.reporting.charts`)."""
from opti_stock.reporting.charts.core import (
    _safe_nice_axis,
    build_iso_service_heatmap,
    build_optistock_pipeline_flow,
    build_pareto_frontier_figure,
    expand_policy_views,
    make_iso_service_explorer,
    make_pareto_frontier_explorer,
    plot_discrete_distribution,
)
from opti_stock.reporting.charts.evaluation_charts import (
    make_calibration_explorer,
    make_pit_histogram_explorer,
    make_wmape_explorer,
)
from opti_stock.reporting.charts.newsvendor_charts import (
    build_newsvendor_savings_ecdf,
    build_newsvendor_savings_heatmap,
    build_newsvendor_savings_raincloud,
    build_stacked_cost_plot,
    make_newsvendor_budget_explorer,
    make_newsvendor_sbc_regime_explorer,
    make_newsvendor_stacked_cost_explorer,
)

__all__ = [
    "build_iso_service_heatmap",
    "build_newsvendor_savings_ecdf",
    "build_newsvendor_savings_heatmap",
    "build_newsvendor_savings_raincloud",
    "build_optistock_pipeline_flow",
    "build_pareto_frontier_figure",
    "build_stacked_cost_plot",
    "expand_policy_views",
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
