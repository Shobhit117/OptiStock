"""Automated HtmlReport and Presentation slide builders (`opti_stock.reporting.builders`)."""
from opti_stock.reporting.builders.common import (
    EQ_CONSTRAINED_NEWSVENDOR,
    EQ_DDLT_CONVOLUTION,
    EQ_DISCRETE_PIT_CRPS,
    EQ_KINGS_FORMULA,
    _PIT_TABLE_FORMATS,
    _merge_csvs,
    _read_optional,
    summarize_backlog_vs_lost_sales_iso,
    summarize_holding_horizon_ablation,
    summarize_kings_vs_ddlt_leaderboard,
    summarize_newsvendor_leaderboard,
    summarize_pit_leaderboard,
)
from opti_stock.reporting.builders.m5_suite import build_m5_suite_report
from opti_stock.reporting.builders.reports import (
    build_forecast_report,
    build_inventory_policy_report,
    build_newsvendor_report,
    build_pipeline_report,
    generate_experiment_artifacts,
)

__all__ = [
    "EQ_CONSTRAINED_NEWSVENDOR",
    "EQ_DDLT_CONVOLUTION",
    "EQ_DISCRETE_PIT_CRPS",
    "EQ_KINGS_FORMULA",
    "build_forecast_report",
    "build_inventory_policy_report",
    "build_m5_suite_report",
    "build_newsvendor_report",
    "build_pipeline_report",
    "generate_experiment_artifacts",
    "summarize_backlog_vs_lost_sales_iso",
    "summarize_holding_horizon_ablation",
    "summarize_kings_vs_ddlt_leaderboard",
    "summarize_newsvendor_leaderboard",
    "summarize_pit_leaderboard",
]
