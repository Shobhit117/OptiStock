"""
Budget-constrained multi-product newsvendor optimization via Lagrangian shadow-price bisection.

What this module does
---------------------
Given a portfolio of ``N`` products with DDLT distributions ``F_i``, selling prices ``p_i``,
purchase costs ``c_i``, shortage penalties ``b_i``, salvage values ``v_i``, and a shared
purchasing budget ``B``, computes the integer target inventory vector ``q = (q_1, ..., q_N)``
that maximizes total expected profit subject to ``sum_i c_i * q_i <= B``.

Mathematical formulation
------------------------
For a single product ``i`` without a budget constraint, the classical newsvendor underage cost
is ``C_u = p_i - c_i + b_i`` and overage cost is ``C_o = c_i - v_i``, giving the unconstrained
critical fractile:

    alpha_i(0) = C_u / (C_u + C_o) = (p_i - c_i + b_i) / (p_i - v_i + b_i)

When a shared budget ``sum_i c_i * q_i <= B`` binds, introducing a Lagrange multiplier
(shadow price of capital) ``k >= 0`` inflates each unit's effective purchase cost from ``c_i``
to ``c_i * (1 + k)``, yielding the shadow-price-adjusted critical fractile:

    alpha_i(k) = clip((p_i - c_i * (1 + k) + b_i) / (p_i - v_i + b_i), 0, 1)
    q_i(k)     = F_i^{-1}(alpha_i(k))

Because ``alpha_i(k)`` and ``q_i(k)`` are monotonically non-increasing in ``k``, total spend
``S(k) = sum_i c_i * q_i(k)`` is monotonically non-increasing in ``k``. We first check if
``k = 0`` satisfies ``S(0) <= B``; if not, we binary-search ``k`` on
``[0, max_i((p_i + b_i) / c_i - 1)]`` (where the upper bound forces every ``alpha_i(k_ub) = 0``)
using the compiled Numba batch quantile kernel :func:`_batch_pmf_quantiles_numba`.

Where this module is used
-------------------------
Called by :func:`probabilistic_modeling.inventory.simulation.resolve_target_inventory` when
``policy="newsvendor"`` (and by ``scripts/run_m5_pipeline.py``).
"""
from dataclasses import dataclass
import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange
from numba.typed import List as NumbaList
from probabilistic_modeling.distributions.discrete import DiscreteDistribution, PredictiveDistribution
from probabilistic_modeling.ddlt import (
    _batch_pmf_quantiles_numba,
    _batch_pmf_quantiles_round_numba,
    _pmf_quantile_round_scalar_numba,
    _pmf_quantile_scalar_numba,
)

logger = logging.getLogger(__name__)

_INV_SQRT2 = 0.70710678118654752440
_SQRT_2PI = 2.50662827463100050242


@njit(cache=True)
def _ndtri_scalar_numba(p: float) -> float:
    """
    IEEE-754 float64 precision standard normal quantile ``Phi^{-1}(p)`` via Acklam's rational
    approximation refined by one cubic-convergence Halley step against ``libm`` ``erfc``.
    """
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if p == 0.5:
        return 0.0

    # Clamp extreme machine-epsilon tails for numerical safety:
    if p < 1e-300:
        p = 1e-300
    elif p > 1.0 - 1e-16:
        p = 1.0 - 1e-16

    # Acklam rational coefficients:
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )

    # Single Halley refinement step -> full IEEE-754 float64 precision (~1e-16):
    # Compute Phi(z) - p without catastrophic cancellation in upper tail:
    if z <= 0.0:
        err = 0.5 * math.erfc(-z * _INV_SQRT2) - p
    else:
        err = (1.0 - p) - 0.5 * math.erfc(z * _INV_SQRT2)
    u = err * _SQRT_2PI * math.exp(0.5 * z * z)
    z = z - u / (1.0 + 0.5 * z * u)
    return z


@njit(cache=True)
def _kings_quantile_float_scalar_numba(mu: float, sigma: float, alpha: float) -> float:
    """Evaluate continuous float64 King's target inventory at critical fractile ``alpha``."""
    if alpha <= 0.0:
        return 0.0
    if sigma <= 0.0:
        return mu if mu > 0.0 else 0.0
    a_clamped = alpha if alpha < 1.0 - 1e-12 else (1.0 - 1e-12)
    raw = mu + _ndtri_scalar_numba(a_clamped) * sigma
    return raw if raw > 0.0 else 0.0


@njit(cache=True)
def _kings_quantile_scalar_numba(mu: float, sigma: float, alpha: float, use_round: bool) -> int:
    """Evaluate integer King's target inventory at critical fractile ``alpha``."""
    if alpha <= 0.0:
        return 0
    raw = _kings_quantile_float_scalar_numba(mu, sigma, alpha)
    if use_round:
        return int(np.rint(raw))
    return int(math.ceil(raw))


@njit(cache=True)
def _kings_quantiles_vec_numba(
    mu_vec: np.ndarray,
    sigma_vec: np.ndarray,
    alpha_vec: np.ndarray,
    use_round: bool,
) -> np.ndarray:
    """Batch-evaluate integer King's target inventory across ``N`` products."""
    n = len(mu_vec)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = _kings_quantile_scalar_numba(
            float(mu_vec[i]), float(sigma_vec[i]), float(alpha_vec[i]), use_round
        )
    return out


@njit(cache=True)
def _kings_quantiles_float_vec_numba(
    mu_vec: np.ndarray,
    sigma_vec: np.ndarray,
    alpha_vec: np.ndarray,
) -> np.ndarray:
    """Batch-evaluate continuous float64 King's target inventory across ``N`` products."""
    n = len(mu_vec)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _kings_quantile_float_scalar_numba(
            float(mu_vec[i]), float(sigma_vec[i]), float(alpha_vec[i])
        )
    return out


@dataclass(init=False)
class PackedDDLTBundle:
    """
    Compressed Sparse Row (CSR) packed representation of an ``(n_items, n_periods)`` grid of
    :class:`DiscreteDistribution` DDLT PMFs (`n_days` is preserved as a backward-compatible alias).

    Why it is useful
    ----------------
    Packing a forecaster's ``n_items * n_periods`` DDLT PMFs once into contiguous 1D arrays allows
    :func:`solve_packed_newsvendor_matrix` to solve multi-product newsvendor problems across
    dozens of economic scenarios and budget regimes in parallel Numba machine code (``~1-3 ms``
    per 42-period x 3,049-SKU panel) without re-running model inference, DDLT convolution, or
    Python object / ``NumbaList`` boxing.
    """

    n_items: int
    n_periods: int
    flat_pmfs: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray
    mins: np.ndarray
    bin_sizes: np.ndarray

    def __init__(
        self,
        n_items: int,
        n_periods: int | None = None,
        flat_pmfs: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
        lengths: np.ndarray | None = None,
        mins: np.ndarray | None = None,
        bin_sizes: np.ndarray | None = None,
        *,
        n_days: int | None = None,
    ):
        eff_p = int(n_days) if n_days is not None else (int(n_periods) if n_periods is not None else None)
        if eff_p is None:
            raise TypeError("PackedDDLTBundle requires 'n_periods' (or 'n_days').")
        if any(x is None for x in (flat_pmfs, offsets, lengths, mins, bin_sizes)):
            raise TypeError("PackedDDLTBundle requires flat_pmfs, offsets, lengths, mins, and bin_sizes.")
        self.n_items = int(n_items)
        self.n_periods = eff_p
        self.flat_pmfs = flat_pmfs
        self.offsets = offsets
        self.lengths = lengths
        self.mins = mins
        self.bin_sizes = bin_sizes

    @property
    def n_days(self) -> int:
        """Backward-compatible alias for `n_periods`."""
        return self.n_periods

    @classmethod
    def from_distributions(
        cls,
        distributions: list[DiscreteDistribution] | pd.Series,
        n_items: int,
        n_periods: int | None = None,
        *,
        n_days: int | None = None,
    ) -> "PackedDDLTBundle":
        """
        Pack ``n_items * n_periods`` distributions ordered in canonical C-contiguous ``(item, period)``
        layout into a :class:`PackedDDLTBundle`.
        """
        eff_periods = int(n_days) if n_days is not None else (int(n_periods) if n_periods is not None else None)
        if eff_periods is None:
            raise TypeError("PackedDDLTBundle.from_distributions requires 'n_periods' (or 'n_days').")
        dist_list = list(distributions)
        expected = int(n_items) * eff_periods
        if len(dist_list) != expected:
            raise ValueError(
                f"Expected n_items * n_periods = {n_items} * {eff_periods} = {expected} distributions, "
                f"got {len(dist_list)}."
            )
        lengths_1d = np.fromiter((len(d.pmf) for d in dist_list), dtype=np.int64, count=expected)
        mins_1d = np.fromiter((int(d.min) for d in dist_list), dtype=np.int64, count=expected)
        bins_1d = np.fromiter((int(d.bin_size) for d in dist_list), dtype=np.int64, count=expected)
        if np.any(mins_1d < 0):
            raise ValueError("Demand distributions must have non-negative minimum support.")

        offsets_1d = np.empty(expected, dtype=np.int64)
        if expected > 0:
            offsets_1d[0] = 0
            if expected > 1:
                np.cumsum(lengths_1d[:-1], out=offsets_1d[1:])
            flat_pmfs = np.concatenate([np.asarray(d.pmf, dtype=np.float64) for d in dist_list])
        else:
            flat_pmfs = np.empty(0, dtype=np.float64)

        return cls(
            n_items=int(n_items),
            n_periods=eff_periods,
            flat_pmfs=np.ascontiguousarray(flat_pmfs, dtype=np.float64),
            offsets=np.ascontiguousarray(offsets_1d.reshape(n_items, eff_periods)),
            lengths=np.ascontiguousarray(lengths_1d.reshape(n_items, eff_periods)),
            mins=np.ascontiguousarray(mins_1d.reshape(n_items, eff_periods)),
            bin_sizes=np.ascontiguousarray(bins_1d.reshape(n_items, eff_periods)),
        )


@njit(parallel=True, cache=True)
def _solve_packed_newsvendor_matrix_numba(
    flat_pmfs: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    sell_price_mat: np.ndarray,
    purchase_cost_vec: np.ndarray,
    shortage_penalty_vec: np.ndarray,
    salvage_value_vec: np.ndarray,
    available_budget: float,
    use_round: bool,
    max_iters: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel Numba kernel solving ``n_days`` independent ``n_items``-product newsvendor problems
    over CSR-packed DDLT PMFs. Returns ``(target_mat, shadow_prices)``.
    """
    n_items, n_days = sell_price_mat.shape
    target_mat = np.zeros((n_items, n_days), dtype=np.int64)
    shadow_prices = np.zeros(n_days, dtype=np.float64)
    if available_budget <= 0.0 or n_items == 0 or n_days == 0:
        return target_mat, shadow_prices

    is_unconstrained = math.isinf(available_budget)

    for t in prange(n_days):
        # 1. Evaluate unconstrained solution at shadow price k = 0:
        spend_0 = 0.0
        max_k_ub = 0.0
        for i in range(n_items):
            p = sell_price_mat[i, t]
            c = purchase_cost_vec[i]
            b = shortage_penalty_vec[i]
            v = salvage_value_vec[i]
            denom = p - v + b
            base_num = p + b
            num = base_num - c
            if num <= 0.0 or denom <= 0.0:
                q_i = 0
            else:
                alpha = num / denom
                if alpha > 1.0:
                    alpha = 1.0
                off = offsets[i, t]
                ln = lengths[i, t]
                pmf = flat_pmfs[off : off + ln]
                if use_round:
                    q_i = _pmf_quantile_round_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
                else:
                    q_i = _pmf_quantile_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
            target_mat[i, t] = q_i
            spend_0 += q_i * c
            cand_ub = base_num / c - 1.0
            if cand_ub > max_k_ub:
                max_k_ub = cand_ub

        if is_unconstrained or spend_0 <= available_budget:
            shadow_prices[t] = 0.0
            continue

        # 2. Bisection search on shadow price k in [0, max_k_ub]:
        k_lb = 0.0
        k_ub = max_k_ub
        for _ in range(max_iters):
            k_mid = 0.5 * (k_lb + k_ub)
            one_plus_k = 1.0 + k_mid
            spend = 0.0
            for i in range(n_items):
                p = sell_price_mat[i, t]
                c = purchase_cost_vec[i]
                b = shortage_penalty_vec[i]
                v = salvage_value_vec[i]
                denom = p - v + b
                num = (p + b) - c * one_plus_k
                if num <= 0.0 or denom <= 0.0:
                    q_i = 0
                else:
                    alpha = num / denom
                    if alpha > 1.0:
                        alpha = 1.0
                    off = offsets[i, t]
                    ln = lengths[i, t]
                    pmf = flat_pmfs[off : off + ln]
                    if use_round:
                        q_i = _pmf_quantile_round_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
                    else:
                        q_i = _pmf_quantile_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
                spend += q_i * c
            if spend <= available_budget:
                k_ub = k_mid
            else:
                k_lb = k_mid
            if (k_ub - k_lb) < tol:
                break

        # 3. Evaluate final feasible integer targets at k_ub:
        one_plus_kub = 1.0 + k_ub
        for i in range(n_items):
            p = sell_price_mat[i, t]
            c = purchase_cost_vec[i]
            b = shortage_penalty_vec[i]
            v = salvage_value_vec[i]
            denom = p - v + b
            num = (p + b) - c * one_plus_kub
            if num <= 0.0 or denom <= 0.0:
                q_i = 0
            else:
                alpha = num / denom
                if alpha > 1.0:
                    alpha = 1.0
                off = offsets[i, t]
                ln = lengths[i, t]
                pmf = flat_pmfs[off : off + ln]
                if use_round:
                    q_i = _pmf_quantile_round_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
                else:
                    q_i = _pmf_quantile_scalar_numba(pmf, int(mins[i, t]), int(bin_sizes[i, t]), alpha)
            target_mat[i, t] = q_i
        shadow_prices[t] = k_ub

    return target_mat, shadow_prices


@njit(parallel=True, cache=True)
def _solve_kings_newsvendor_matrix_numba(
    mu_mat: np.ndarray,
    sigma_mat: np.ndarray,
    sell_price_mat: np.ndarray,
    purchase_cost_vec: np.ndarray,
    shortage_penalty_vec: np.ndarray,
    salvage_value_vec: np.ndarray,
    available_budget: float,
    use_round: bool,
    max_iters: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel Numba kernel solving ``n_days`` independent ``n_items``-product King's Gaussian
    newsvendor problems. Returns ``(target_mat, shadow_prices)``.
    """
    n_items, n_days = sell_price_mat.shape
    target_mat = np.zeros((n_items, n_days), dtype=np.int64)
    shadow_prices = np.zeros(n_days, dtype=np.float64)
    if available_budget <= 0.0 or n_items == 0 or n_days == 0:
        return target_mat, shadow_prices

    is_unconstrained = math.isinf(available_budget)

    for t in prange(n_days):
        spend_0 = 0.0
        max_k_ub = 0.0
        for i in range(n_items):
            p = sell_price_mat[i, t]
            c = purchase_cost_vec[i]
            b = shortage_penalty_vec[i]
            v = salvage_value_vec[i]
            denom = p - v + b
            base_num = p + b
            num = base_num - c
            if num <= 0.0 or denom <= 0.0:
                q_i = 0
            else:
                alpha = num / denom
                if alpha > 1.0:
                    alpha = 1.0
                q_i = _kings_quantile_scalar_numba(mu_mat[i, t], sigma_mat[i, t], alpha, use_round)
            target_mat[i, t] = q_i
            spend_0 += q_i * c
            cand_ub = base_num / c - 1.0
            if cand_ub > max_k_ub:
                max_k_ub = cand_ub

        if is_unconstrained or spend_0 <= available_budget:
            shadow_prices[t] = 0.0
            continue

        k_lb = 0.0
        k_ub = max_k_ub
        for _ in range(max_iters):
            k_mid = 0.5 * (k_lb + k_ub)
            one_plus_k = 1.0 + k_mid
            spend = 0.0
            for i in range(n_items):
                p = sell_price_mat[i, t]
                c = purchase_cost_vec[i]
                b = shortage_penalty_vec[i]
                v = salvage_value_vec[i]
                denom = p - v + b
                num = (p + b) - c * one_plus_k
                if num <= 0.0 or denom <= 0.0:
                    q_i = 0
                else:
                    alpha = num / denom
                    if alpha > 1.0:
                        alpha = 1.0
                    q_i = _kings_quantile_scalar_numba(mu_mat[i, t], sigma_mat[i, t], alpha, use_round)
                spend += q_i * c
            if spend <= available_budget:
                k_ub = k_mid
            else:
                k_lb = k_mid
            if (k_ub - k_lb) < tol:
                break

        one_plus_kub = 1.0 + k_ub
        for i in range(n_items):
            p = sell_price_mat[i, t]
            c = purchase_cost_vec[i]
            b = shortage_penalty_vec[i]
            v = salvage_value_vec[i]
            denom = p - v + b
            num = (p + b) - c * one_plus_kub
            if num <= 0.0 or denom <= 0.0:
                q_i = 0
            else:
                alpha = num / denom
                if alpha > 1.0:
                    alpha = 1.0
                q_i = _kings_quantile_scalar_numba(mu_mat[i, t], sigma_mat[i, t], alpha, use_round)
            target_mat[i, t] = q_i
        shadow_prices[t] = k_ub

    return target_mat, shadow_prices


def solve_packed_newsvendor_matrix(
    packed: PackedDDLTBundle,
    sell_price_mat: np.ndarray,
    purchase_cost_vec: np.ndarray,
    shortage_penalty_vec: np.ndarray,
    available_budget: float,
    salvage_value_vec: np.ndarray | None = None,
    quantile_rounding: str = "ceil",
    max_iters: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve ``n_days`` independent multi-product newsvendor problems across a pre-packed
    :class:`PackedDDLTBundle`. Returns ``(target_mat, shadow_prices)``.
    """
    r_norm = str(quantile_rounding).strip().lower()
    if r_norm not in ("ceil", "round"):
        raise ValueError(f"quantile_rounding must be 'ceil' or 'round', got {quantile_rounding!r}.")
    n_items, n_periods = packed.n_items, packed.n_periods
    sp_mat = np.ascontiguousarray(sell_price_mat, dtype=np.float64)
    pc_vec = np.ascontiguousarray(purchase_cost_vec, dtype=np.float64)
    sh_vec = np.ascontiguousarray(shortage_penalty_vec, dtype=np.float64)
    sv_vec = (
        np.zeros(n_items, dtype=np.float64)
        if salvage_value_vec is None
        else np.ascontiguousarray(salvage_value_vec, dtype=np.float64)
    )
    if sp_mat.shape != (n_items, n_periods):
        raise ValueError(f"Expected sell_price_mat shape ({n_items}, {n_periods}), got {sp_mat.shape}.")
    return _solve_packed_newsvendor_matrix_numba(
        packed.flat_pmfs,
        packed.offsets,
        packed.lengths,
        packed.mins,
        packed.bin_sizes,
        sp_mat,
        pc_vec,
        sh_vec,
        sv_vec,
        float(available_budget),
        r_norm == "round",
        int(max_iters),
        float(tol),
    )


def solve_kings_newsvendor_matrix(
    mu_mat: np.ndarray,
    sigma_mat: np.ndarray,
    sell_price_mat: np.ndarray,
    purchase_cost_vec: np.ndarray,
    shortage_penalty_vec: np.ndarray,
    available_budget: float,
    salvage_value_vec: np.ndarray | None = None,
    rounding: str = "ceil",
    max_iters: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve ``n_days`` independent multi-product King's Gaussian newsvendor problems across
    ``(mu_mat, sigma_mat)`` of shape ``(n_items, n_days)``. Returns ``(target_mat, shadow_prices)``.
    """
    r_norm = str(rounding).strip().lower()
    if r_norm not in ("ceil", "round"):
        raise ValueError(f"rounding must be 'ceil' or 'round', got {rounding!r}.")
    sp_mat = np.ascontiguousarray(sell_price_mat, dtype=np.float64)
    n_items, n_days = sp_mat.shape
    m_mat = np.ascontiguousarray(mu_mat, dtype=np.float64)
    s_mat = np.ascontiguousarray(sigma_mat, dtype=np.float64)
    pc_vec = np.ascontiguousarray(purchase_cost_vec, dtype=np.float64)
    sh_vec = np.ascontiguousarray(shortage_penalty_vec, dtype=np.float64)
    sv_vec = (
        np.zeros(n_items, dtype=np.float64)
        if salvage_value_vec is None
        else np.ascontiguousarray(salvage_value_vec, dtype=np.float64)
    )
    if m_mat.shape != (n_items, n_days) or s_mat.shape != (n_items, n_days):
        raise ValueError(f"Expected mu_mat and sigma_mat of shape ({n_items}, {n_days}).")
    return _solve_kings_newsvendor_matrix_numba(
        m_mat,
        s_mat,
        sp_mat,
        pc_vec,
        sh_vec,
        sv_vec,
        float(available_budget),
        r_norm == "round",
        int(max_iters),
        float(tol),
    )


def _validate_newsvendor_economics(
    num_products: int,
    selling_price: Any,
    purchase_cost: Any,
    shortage_penalty: Any,
    available_budget: float,
    salvage_value: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if num_products != len(selling_price):
        raise ValueError(f"Selling price length mismatch: expected {num_products}, got {len(selling_price)}.")
    if num_products != len(purchase_cost):
        raise ValueError(f"Purchase cost length mismatch: expected {num_products}, got {len(purchase_cost)}.")
    if num_products != len(shortage_penalty):
        raise ValueError(f"Shortage penalty length mismatch: expected {num_products}, got {len(shortage_penalty)}.")

    sp = np.asarray(selling_price, dtype=float)
    pc = np.asarray(purchase_cost, dtype=float)
    sh = np.asarray(shortage_penalty, dtype=float)

    if salvage_value is None:
        sv = np.zeros(num_products, dtype=float)
    else:
        if num_products != len(salvage_value):
            raise ValueError(f"Salvage value length mismatch: expected {num_products}, got {len(salvage_value)}.")
        sv = np.asarray(salvage_value, dtype=float)

    if np.any(sp <= 0):
        raise ValueError("Selling price must be positive.")
    if np.any(pc <= 0):
        raise ValueError("Purchase cost must be positive.")
    if np.any(sh < 0):
        raise ValueError("Shortage penalty must be non-negative.")
    if np.any(sv >= pc):
        raise ValueError("Salvage value must be strictly less than purchase cost.")
    if available_budget < 0:
        raise ValueError("Available budget must be non-negative.")
    return sp, pc, sh, sv


def solve_multi_product_newsvendor(
    demand_distributions: list[PredictiveDistribution] | pd.Series,
    selling_price: list[float] | np.ndarray,
    purchase_cost: list[float] | np.ndarray,
    shortage_penalty: list[float] | np.ndarray,
    available_budget: float,
    salvage_value: list[float] | np.ndarray | None = None,
    max_iters: int = 200,
    tol: float = 1e-4,
    quantile_rounding: str = "ceil",
) -> np.ndarray:
    """
    Solve a single budget-constrained multi-product newsvendor problem over ``num_products`` items.

    Supports both discrete integer DDLT distributions (:class:`DiscreteDistribution` with
    ``quantile_rounding in ("ceil", "round")``) and continuous predictive distributions
    (such as :class:`ContinuousQuantileDistribution`, or ``quantile_rounding="none"``, returning
    ``float64`` quantities).
    """
    r_norm = str(quantile_rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(
            f"quantile_rounding must be 'ceil', 'round', or 'none', got {quantile_rounding!r}."
        )
    use_round = r_norm == "round"

    demand_list = list(demand_distributions)
    num_products = len(demand_list)
    selling_price, purchase_cost, shortage_penalty, salvage_value = _validate_newsvendor_economics(
        num_products, selling_price, purchase_cost, shortage_penalty, available_budget, salvage_value
    )

    all_discrete = all(isinstance(distr, DiscreteDistribution) for distr in demand_list)
    use_continuous = (r_norm == "none") or (not all_discrete)

    if not use_continuous:
        mins = np.array([distr.min for distr in demand_list], dtype=np.int64)
        if np.any(mins < 0):
            raise ValueError("Demand must be non-negative.")
        if available_budget == 0 or num_products == 0:
            return np.zeros(num_products, dtype=np.int64)
        bin_sizes = np.array([distr.bin_size for distr in demand_list], dtype=np.int64)
        pmfs = NumbaList()
        for distr in demand_list:
            pmfs.append(distr.pmf)
    else:
        for distr in demand_list:
            if isinstance(distr, DiscreteDistribution) and distr.min < 0:
                raise ValueError("Demand must be non-negative.")
        if available_budget == 0 or num_products == 0:
            return np.zeros(num_products, dtype=np.float64)

    # Denominator of the critical fractile: C_u + C_o = (p - c + b) + (c - v) = p - v + b
    denom = selling_price - salvage_value + shortage_penalty
    base_num = selling_price + shortage_penalty
    safe_denom = np.where(denom > 1e-12, denom, 1.0)

    def opt_inventory(k: float) -> np.ndarray:
        num = base_num - purchase_cost * (1.0 + k)
        zero_mask = (num <= 0.0) | (denom <= 0.0)
        alpha = np.where(zero_mask, 0.0, np.clip(num / safe_denom, 0.0, 1.0))
        if use_continuous:
            q_f = np.empty(num_products, dtype=np.float64)
            for idx_p, distr in enumerate(demand_list):
                if zero_mask[idx_p]:
                    q_f[idx_p] = 0.0
                else:
                    q_val = np.atleast_1d(distr.quantile(float(alpha[idx_p])))[0]
                    q_f[idx_p] = max(0.0, float(q_val))
            return q_f
        if use_round:
            q = _batch_pmf_quantiles_round_numba(pmfs, mins, bin_sizes, alpha)
        else:
            q = _batch_pmf_quantiles_numba(pmfs, mins, bin_sizes, alpha)
        return np.where(zero_mask, 0, q)

    # 1. Check whether the unconstrained newsvendor solution (k = 0) already fits within the budget:
    x = opt_inventory(0.0)
    if np.isinf(available_budget):
        return x
    unconstrained_spend = float(np.sum(x * purchase_cost))
    if unconstrained_spend <= available_budget:
        logger.debug(
            "Unconstrained newsvendor solution satisfies budget (spend=%.2f <= %.2f)",
            unconstrained_spend,
            available_budget,
        )
        return x
    logger.debug("Iteration 0 (unconstrained): budget used = %.2f > %.2f", unconstrained_spend, available_budget)

    # 2. Bracket the shadow price k: at k_ub = max_i((p_i + b_i)/c_i - 1), every alpha_i(k_ub) == 0 -> q_i == 0.
    k_lb = 0.0
    k_ub = max(0.0, float(np.max(base_num / purchase_cost - 1.0)))

    # 3. Bisection search on k:
    for i in range(max_iters):
        k_mid = 0.5 * (k_lb + k_ub)
        x = opt_inventory(k_mid)
        budget_used = float(np.sum(x * purchase_cost))
        logger.debug("Iteration %d: lb = %.6f, ub = %.6f, budget used = %.2f", i, k_lb, k_ub, budget_used)

        if budget_used <= available_budget:
            k_ub = k_mid
        else:
            k_lb = k_mid

        if (k_ub - k_lb < tol):
            break
    # Evaluate at k_ub (which is guaranteed to satisfy budget_used <= available_budget):
    x = opt_inventory(k_ub)
    return x


def solve_multi_product_newsvendor_kings(
    mu_ddlt: list[float] | np.ndarray,
    sigma_king: list[float] | np.ndarray,
    selling_price: list[float] | np.ndarray,
    purchase_cost: list[float] | np.ndarray,
    shortage_penalty: list[float] | np.ndarray,
    available_budget: float,
    salvage_value: list[float] | np.ndarray | None = None,
    rounding: str = "ceil",
    max_iters: int = 200,
    tol: float = 1e-4,
) -> np.ndarray:
    """
    Solve a single budget-constrained multi-product newsvendor problem using **King's Gaussian
    DDLT quantiles**:

        q_i(k) = round_or_ceil(max(0, mu_ddlt_i + Phi^{-1}(alpha_i(k)) * sigma_king_i))

    for ``alpha_i(k) > 0`` and ``0`` when ``alpha_i(k) <= 0``, subject to
    ``sum_i c_i * q_i(k) <= available_budget``.
    """
    r_norm = str(rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(f"rounding must be 'ceil', 'round', or 'none', got {rounding!r}.")
    use_round = r_norm == "round"
    use_continuous = r_norm == "none"

    mu_arr = np.ascontiguousarray(mu_ddlt, dtype=np.float64)
    sigma_arr = np.ascontiguousarray(sigma_king, dtype=np.float64)
    num_products = len(mu_arr)
    if len(sigma_arr) != num_products:
        raise ValueError(f"sigma_king length mismatch: expected {num_products}, got {len(sigma_arr)}.")
    if np.any(mu_arr < 0.0) or np.any(sigma_arr < 0.0):
        raise ValueError("mu_ddlt and sigma_king must be non-negative.")

    selling_price, purchase_cost, shortage_penalty, salvage_value = _validate_newsvendor_economics(
        num_products, selling_price, purchase_cost, shortage_penalty, available_budget, salvage_value
    )
    if available_budget == 0 or num_products == 0:
        return np.zeros(num_products, dtype=np.float64 if use_continuous else np.int64)

    denom = selling_price - salvage_value + shortage_penalty
    base_num = selling_price + shortage_penalty
    safe_denom = np.where(denom > 1e-12, denom, 1.0)

    def opt_inventory(k: float) -> np.ndarray:
        num = base_num - purchase_cost * (1.0 + k)
        alpha = np.where((num <= 0.0) | (denom <= 0.0), 0.0, np.clip(num / safe_denom, 0.0, 1.0))
        if use_continuous:
            return _kings_quantiles_float_vec_numba(mu_arr, sigma_arr, alpha)
        return _kings_quantiles_vec_numba(mu_arr, sigma_arr, alpha, use_round)

    x = opt_inventory(0.0)
    if np.isinf(available_budget):
        return x
    if float(np.sum(x * purchase_cost)) <= available_budget:
        return x

    k_lb = 0.0
    k_ub = max(0.0, float(np.max(base_num / purchase_cost - 1.0)))
    for _ in range(max_iters):
        k_mid = 0.5 * (k_lb + k_ub)
        x = opt_inventory(k_mid)
        if float(np.sum(x * purchase_cost)) <= available_budget:
            k_ub = k_mid
        else:
            k_lb = k_mid
        if (k_ub - k_lb) < tol:
            break
    return opt_inventory(k_ub)


def _resolve_group_budget(
    total_budget: float | dict[object, float],
    group_key: object,
    sub_df: pd.DataFrame,
) -> float:
    if not isinstance(total_budget, dict):
        return float(total_budget)
    if group_key in total_budget:
        return float(total_budget[group_key])
    if isinstance(group_key, tuple):
        for elem in group_key:
            if elem in total_budget:
                return float(total_budget[elem])
    if "store_id" in sub_df.columns and len(sub_df) > 0:
        st = sub_df["store_id"].iloc[0]
        if st in total_budget:
            return float(total_budget[st])
        if str(st) in total_budget:
            return float(total_budget[str(st)])
    if "default" in total_budget:
        return float(total_budget["default"])
    raise KeyError(f"Could not resolve budget for group {group_key!r} from budget dictionary.")


def _solve_multi_product_newsvendor(
    df: pd.DataFrame,
    total_budget: float | dict[object, float],
    out_col_name: str = 'target_inventory',
    group_cols: list[str] | None = None,
    quantile_rounding: str = "ceil",
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_multi_product_newsvendor`.
    """
    t0 = time.perf_counter()
    has_salvage = 'salvage_value' in df.columns

    if group_cols is not None:
        valid_group_cols = [c for c in group_cols if c in df.columns]
        if valid_group_cols and (
            df[valid_group_cols].drop_duplicates().shape[0] > 1 or isinstance(total_budget, dict)
        ):
            groups = list(df.groupby(valid_group_cols, observed=True).groups.items())
            budget_desc = "per-store dict" if isinstance(total_budget, dict) else f"{float(total_budget):.2f} each"
            logger.info(
                "Solving %d independent multi-product newsvendor problems (grouped by %s, budget=%s)...",
                len(groups),
                valid_group_cols,
                budget_desc,
            )
            is_cont_nv = str(quantile_rounding).strip().lower() in ("none", "exact", "continuous") or not all(
                isinstance(d, DiscreteDistribution) for d in df["demand_distribution"]
            )
            result_df = df.drop(columns=['demand_distribution']).copy()
            result_df[out_col_name] = np.zeros(len(result_df), dtype=np.float64 if is_cont_nv else np.int64)
            spends = []
            for group_key, idx in groups:
                sub = df.loc[idx]
                grp_budget = _resolve_group_budget(total_budget, group_key, sub)
                inv = solve_multi_product_newsvendor(
                    sub['demand_distribution'],
                    sub['sell_price'].to_numpy(),
                    sub['purchase_cost'].to_numpy(),
                    sub['shortage_penalty'].to_numpy(),
                    grp_budget,
                    salvage_value=sub['salvage_value'].to_numpy() if has_salvage else None,
                    quantile_rounding=quantile_rounding,
                )
                result_df.loc[idx, out_col_name] = inv
                spends.append(float(np.sum(inv * sub['purchase_cost'].to_numpy())))
            logger.info(
                "Completed %d newsvendor problems in %.2fs (budget used min=%.2f, mean=%.2f, max=%.2f)",
                len(groups),
                time.perf_counter() - t0,
                min(spends),
                float(np.mean(spends)),
                max(spends),
            )
            return result_df

    scalar_budget = _resolve_group_budget(total_budget, None, df)
    logger.info(
        "Solving multi-product newsvendor problem for %d products (budget=%.2f)...",
        len(df),
        scalar_budget,
    )
    demand_distributions = df['demand_distribution']  # do not create a copy of this column
    selling_price = df['sell_price'].to_numpy()
    purchase_cost = df['purchase_cost'].to_numpy()
    shortage_penalty = df['shortage_penalty'].to_numpy()
    salvage_value = df['salvage_value'].to_numpy() if has_salvage else None
    result_df = df.drop(columns=['demand_distribution']).copy()
    inv = solve_multi_product_newsvendor(
        demand_distributions,
        selling_price,
        purchase_cost,
        shortage_penalty,
        scalar_budget,
        salvage_value=salvage_value,
        quantile_rounding=quantile_rounding,
    )
    result_df[out_col_name] = inv
    logger.info(
        "Completed newsvendor problem in %.2fs (budget used=%.2f / %.2f, total units=%d)",
        time.perf_counter() - t0,
        float(np.sum(inv * purchase_cost)),
        scalar_budget,
        int(np.sum(inv)),
    )
    return result_df


def _solve_multi_product_newsvendor_kings(
    df: pd.DataFrame,
    mu_ddlt: np.ndarray,
    sigma_king: np.ndarray,
    total_budget: float | dict[object, float],
    out_col_name: str = "target_inventory",
    group_cols: list[str] | None = None,
    rounding: str = "ceil",
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_multi_product_newsvendor_kings`.
    """
    t0 = time.perf_counter()
    has_salvage = "salvage_value" in df.columns
    result_df = df.drop(columns=["demand_distribution"]).copy() if "demand_distribution" in df.columns else df.copy()
    mu_arr = np.asarray(mu_ddlt, dtype=np.float64)
    sigma_arr = np.asarray(sigma_king, dtype=np.float64)

    if group_cols is not None:
        valid_group_cols = [c for c in group_cols if c in result_df.columns]
        if valid_group_cols and (
            result_df[valid_group_cols].drop_duplicates().shape[0] > 1 or isinstance(total_budget, dict)
        ):
            is_cont_k = str(rounding).strip().lower() in ("none", "exact", "continuous")
            pos_df = result_df[valid_group_cols].reset_index(drop=True)
            groups = list(pos_df.groupby(valid_group_cols, observed=True).indices.items())
            out_inv = np.zeros(len(result_df), dtype=np.float64 if is_cont_k else np.int64)
            spends = []
            sp_all = result_df["sell_price"].to_numpy(dtype=np.float64)
            pc_all = result_df["purchase_cost"].to_numpy(dtype=np.float64)
            sh_all = result_df["shortage_penalty"].to_numpy(dtype=np.float64)
            sv_all = result_df["salvage_value"].to_numpy(dtype=np.float64) if has_salvage else None
            for group_key, pos_idx in groups:
                sub = result_df.iloc[pos_idx]
                grp_budget = _resolve_group_budget(total_budget, group_key, sub)
                inv = solve_multi_product_newsvendor_kings(
                    mu_arr[pos_idx],
                    sigma_arr[pos_idx],
                    sp_all[pos_idx],
                    pc_all[pos_idx],
                    sh_all[pos_idx],
                    grp_budget,
                    salvage_value=sv_all[pos_idx] if sv_all is not None else None,
                    rounding=rounding,
                )
                out_inv[pos_idx] = inv
                spends.append(float(np.sum(inv * pc_all[pos_idx])))
            result_df[out_col_name] = out_inv
            logger.info(
                "Completed %d King's newsvendor problems in %.2fs (budget used min=%.2f, mean=%.2f, max=%.2f)",
                len(groups),
                time.perf_counter() - t0,
                min(spends),
                float(np.mean(spends)),
                max(spends),
            )
            return result_df

    scalar_budget = _resolve_group_budget(total_budget, None, result_df)
    inv = solve_multi_product_newsvendor_kings(
        mu_arr,
        sigma_arr,
        result_df["sell_price"].to_numpy(dtype=np.float64),
        result_df["purchase_cost"].to_numpy(dtype=np.float64),
        result_df["shortage_penalty"].to_numpy(dtype=np.float64),
        scalar_budget,
        salvage_value=result_df["salvage_value"].to_numpy(dtype=np.float64) if has_salvage else None,
        rounding=rounding,
    )
    result_df[out_col_name] = inv
    return result_df
