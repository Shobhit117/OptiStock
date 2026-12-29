"""
Numba-accelerated multi-period inventory replenishment simulation (`opti_stock.inventory.simulation`).
"""
from opti_stock.inventory.simulation.custom_shelf import (
    _simulate_trajectory_custom_shelf_policy,
)
from opti_stock.inventory.simulation.kernels import (
    MOQ_MODE_ALWAYS,
    MOQ_MODE_SKIP,
    MOQ_MODE_TOP_UP,
    PACK_ROUND_CEIL,
    PACK_ROUND_FLOOR,
    PACK_ROUND_NEAREST,
    _compute_desired_order_float_numba,
    _deplete_fifo_numba,
    _parse_case_pack_rounding,
    _parse_moq_mode,
    _sample_lead_times_numba,
    _simulate_inventory_mc_ext_numba,
    _simulate_inventory_mc_numba,
    _simulate_inventory_trajectory_core_numba,
    _simulate_inventory_trajectory_ext_numba,
    _simulate_inventory_trajectory_numba,
)
from opti_stock.inventory.simulation.kings import (
    REGIME_ADAPTIVE_ROUNDING,
    _compute_historical_demand_moments,
    _discover_forecast_horizon_cols,
    _lead_time_mean_var_vectors,
    _resolve_per_row_rounding_is_round,
    _resolve_per_row_service_levels,
    _resolve_row_regime_names,
    _sum_forecast_over_exposure,
    compute_forecast_kings_target_inventory,
    compute_kings_target_inventory,
)
from opti_stock.inventory.simulation.kpis import (
    InventorySimulationResult,
    compute_simulation_kpis,
)
from opti_stock.inventory.simulation.simulator import (
    InventorySimulator,
    _parse_warmup_spec,
    _resolve_case_pack_alias,
    simulate_inventory,
)
from opti_stock.inventory.simulation.targets import (
    _normalize_economic_aliases,
    _resolve_newsvendor_exact,
    _resolve_newsvendor_kings,
    _resolve_quantile_targets,
    _resolve_quantity_dtype,
    resolve_target_inventory,
)

__all__ = [
    "InventorySimulationResult",
    "InventorySimulator",
    "MOQ_MODE_ALWAYS",
    "MOQ_MODE_SKIP",
    "MOQ_MODE_TOP_UP",
    "PACK_ROUND_CEIL",
    "PACK_ROUND_FLOOR",
    "PACK_ROUND_NEAREST",
    "REGIME_ADAPTIVE_ROUNDING",
    "compute_forecast_kings_target_inventory",
    "compute_kings_target_inventory",
    "compute_simulation_kpis",
    "resolve_target_inventory",
    "simulate_inventory",
]
