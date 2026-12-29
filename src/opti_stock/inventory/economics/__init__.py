"""
Synthetic unit economics and causal working-capital budgets (`opti_stock.inventory.economics`).
"""
from opti_stock.inventory.economics.budgets import (
    _compute_causal_reference_budgets,
    _filter_up_to_period,
    _resolve_expected_lead_times,
    _slice_trailing_budget_window,
    summarize_economic_scenario,
    validate_economic_dataframe,
)
from opti_stock.inventory.economics.generator import (
    _prepare_causal_inputs,
    attach_dynamic_economics,
    generate_economic_scenario,
    generate_economic_scenario_suite,
)
from opti_stock.inventory.economics.scenarios import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    DEFAULT_DEPARTMENT_PRIORS,
    DepartmentEconPrior,
    ECONOMIC_SCENARIOS,
    EconomicScenarioBundle,
    EconomicScenarioSpec,
    SCENARIO_SPECS,
    UNCONSTRAINED_BUDGET_SENTINEL,
)

__all__ = [
    "DEFAULT_BUDGET_TIGHTNESS_GRID",
    "DEFAULT_DEPARTMENT_PRIORS",
    "DepartmentEconPrior",
    "ECONOMIC_SCENARIOS",
    "EconomicScenarioBundle",
    "EconomicScenarioSpec",
    "SCENARIO_SPECS",
    "UNCONSTRAINED_BUDGET_SENTINEL",
    "attach_dynamic_economics",
    "generate_economic_scenario",
    "generate_economic_scenario_suite",
    "summarize_economic_scenario",
    "validate_economic_dataframe",
]
