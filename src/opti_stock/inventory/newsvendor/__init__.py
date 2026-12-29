"""
Budget- and multi-constraint multi-product newsvendor optimization (`opti_stock.inventory.newsvendor`).
"""
from opti_stock.inventory.newsvendor.constrained import (
    _resolve_df_vector_or_scalar,
    _solve_constrained_newsvendor_df,
    solve_constrained_newsvendor,
)
from opti_stock.inventory.newsvendor.constrained_kings import (
    _solve_constrained_newsvendor_kings_df,
    solve_constrained_newsvendor_kings,
)
from opti_stock.inventory.newsvendor.gaussian import (
    GaussianDemandDistribution,
    _INV_SQRT2,
    _INV_SQRT_PI,
    _SQRT_2PI,
    _kings_quantile_float_scalar_numba,
    _kings_quantile_scalar_numba,
    _kings_quantiles_float_vec_numba,
    _kings_quantiles_vec_numba,
    _ndtri_scalar_numba,
    _std_norm_cdf_numba,
    _std_norm_loss_g_numba,
    _std_norm_pdf_numba,
)
from opti_stock.inventory.newsvendor.lagrangian_kernels import (
    _bisect_1d_constrained_numba,
    _eval_lagrangian_dual_bound_numba,
    _eval_total_cost_numba,
    _primal_polish_lattice_numba,
    _solve_all_items_penalized_numba,
    _solve_single_item_penalized_numba,
)
from opti_stock.inventory.newsvendor.milp import (
    _broadcast_1d_param,
    _build_incremental_pwl_model,
    _reconstruct_x_from_deltas,
)
from opti_stock.inventory.newsvendor.oda_kernels import (
    _solve_oda_constrained_numba,
    _solve_oda_table_item_numba,
    _solve_single_item_oda_smooth_numba,
)
from opti_stock.inventory.newsvendor.packed import (
    PackedDDLTBundle,
    _resolve_group_budget,
    _solve_kings_newsvendor_matrix_numba,
    _solve_multi_product_newsvendor,
    _solve_multi_product_newsvendor_kings,
    _solve_packed_newsvendor_matrix_numba,
    _validate_newsvendor_economics,
    solve_kings_newsvendor_matrix,
    solve_multi_product_newsvendor,
    solve_multi_product_newsvendor_kings,
    solve_packed_newsvendor_matrix,
)
from opti_stock.inventory.newsvendor.perishable import (
    _coerce_to_discrete_for_conv,
    _convolve_discrete_power,
    _fallback_moments_for_rows,
    _hurdle_glm_single_moments_numba,
    _quantiles_to_moments_3d_numba,
    _resolve_shelf_life_array,
    build_perishable_mixture_distribution,
    build_shelf_life_distribution,
    compute_shelf_life_demand,
)
from opti_stock.inventory.newsvendor.slots import (
    NewsvendorResult,
    _SLOT_DISCRETE,
    _SLOT_GAUSSIAN,
    _SLOT_KNOTS,
    _SLOT_NONE,
    _eval_item_cost_numba,
    _eval_item_deriv_numba,
    _eval_slot_cdf_numba,
    _eval_slot_excess_numba,
    _pack_distribution_slots,
)

__all__ = [
    "GaussianDemandDistribution",
    "NewsvendorResult",
    "PackedDDLTBundle",
    "build_perishable_mixture_distribution",
    "build_shelf_life_distribution",
    "compute_shelf_life_demand",
    "solve_constrained_newsvendor",
    "solve_constrained_newsvendor_kings",
    "solve_kings_newsvendor_matrix",
    "solve_multi_product_newsvendor",
    "solve_multi_product_newsvendor_kings",
    "solve_packed_newsvendor_matrix",
]
