"""Inventory decision layer: multi-product newsvendor, unit economics, and multi-period replenishment simulation."""
from probabilistic_modeling.inventory.economics import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    DEFAULT_DEPARTMENT_PRIORS,
    ECONOMIC_SCENARIOS,
    SCENARIO_SPECS,
    UNCONSTRAINED_BUDGET_SENTINEL,
    DepartmentEconPrior,
    EconomicScenarioBundle,
    EconomicScenarioSpec,
    attach_dynamic_economics,
    generate_economic_scenario,
    generate_economic_scenario_suite,
    summarize_economic_scenario,
    validate_economic_dataframe,
)
from probabilistic_modeling.inventory.newsvendor import solve_multi_product_newsvendor
from probabilistic_modeling.inventory.simulation import (
    InventorySimulationResult,
    InventorySimulator,
    compute_forecast_kings_target_inventory,
    compute_kings_target_inventory,
    compute_simulation_kpis,
    resolve_target_inventory,
    simulate_inventory,
)

__all__ = [
    "DEFAULT_BUDGET_TIGHTNESS_GRID",
    "DEFAULT_DEPARTMENT_PRIORS",
    "DepartmentEconPrior",
    "ECONOMIC_SCENARIOS",
    "EconomicScenarioBundle",
    "EconomicScenarioSpec",
    "InventorySimulationResult",
    "InventorySimulator",
    "SCENARIO_SPECS",
    "UNCONSTRAINED_BUDGET_SENTINEL",
    "attach_dynamic_economics",
    "compute_forecast_kings_target_inventory",
    "compute_kings_target_inventory",
    "compute_simulation_kpis",
    "generate_economic_scenario",
    "generate_economic_scenario_suite",
    "resolve_target_inventory",
    "simulate_inventory",
    "solve_multi_product_newsvendor",
    "summarize_economic_scenario",
    "validate_economic_dataframe",
]

