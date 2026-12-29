"""
Numba-accelerated Demand-During-Lead-Time (DDLT) calculation and discrete convolution kernels (`opti_stock.ddlt`).
"""
from opti_stock.ddlt.calculator import DDLTCalculator
from opti_stock.ddlt.convolution import (
    DEFAULT_SUPPORT_TOL,
    DEFAULT_TAIL_TOL,
    FFT_CONVOLVE_THRESHOLD,
    FFT_MIN_SIDE,
    HAS_ROCKET_FFT,
    MIN_SUPPORT_TOL,
    QUANTILE_BSEARCH_MIN_QUERIES,
    QUANTILE_BSEARCH_MIN_SUPPORT,
    SUPPORT_TOL_SAFETY_FACTOR,
    _LEFT_LIMIT_EPS,
    _convolve_1d_numba,
    _direct_convolve_1d_numba,
    _fft_convolve_1d_numba,
    _fft_convolve_radix2_numba,
    _inplace_fft_radix2_numba,
    _trim_pmf_numba,
    support_tol_for_service_level,
)
from opti_stock.ddlt.pmf_kernels import (
    _count_pmf_truncated_numba,
    _ddlt_from_glm_batch_numba,
    _ddlt_from_glm_row_numba,
    _ddlt_from_hurdle_glm_row_numba,
    _ddlt_from_quantiles_batch_numba,
    _ddlt_from_quantiles_row_numba,
    _hurdle_count_pmf_truncated_numba,
    _quantiles_to_mean_batch_numba,
    _quantiles_to_pmf_numba,
    _random_sum_aligned_numba,
)
from opti_stock.ddlt.quantiles_kernels import (
    _batch_cdf_quantiles_numba,
    _batch_pmf_quantiles_numba,
    _batch_pmf_quantiles_round_numba,
    _build_cdfs_flat_numba,
    _build_prefix_cdfs_numba,
    _cdf_quantile_scalar_numba,
    _pmf_crps_numba,
    _pmf_crps_scalar_numba,
    _pmf_quantile_round_scalar_numba,
    _pmf_quantile_scalar_numba,
    _pmf_quantiles_linear_numba,
    _pmf_quantiles_numba,
    _pmf_to_cdf_numba,
    build_cdf_table,
)

__all__ = [
    "DDLTCalculator",
    "DEFAULT_SUPPORT_TOL",
    "DEFAULT_TAIL_TOL",
    "HAS_ROCKET_FFT",
    "build_cdf_table",
    "support_tol_for_service_level",
]
