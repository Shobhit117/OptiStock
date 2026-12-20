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
Called by :func:`opti_stock.inventory.simulation.resolve_target_inventory` when
``policy="newsvendor"`` (and by ``scripts/run_m5_pipeline.py``).
"""
from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange
from numba.typed import List as NumbaList
from scipy import optimize, sparse

from opti_stock.distributions.discrete import DiscreteDistribution, PredictiveDistribution
from opti_stock.ddlt import (
    DDLTCalculator,
    DEFAULT_SUPPORT_TOL,
    _batch_pmf_quantiles_numba,
    _batch_pmf_quantiles_round_numba,
    _pmf_quantile_round_scalar_numba,
    _pmf_quantile_scalar_numba,
    _quantiles_to_pmf_numba,
)

logger = logging.getLogger(__name__)

_INV_SQRT2 = 0.70710678118654752440
_SQRT_2PI = 2.50662827463100050242
_INV_SQRT_PI = 0.56418958354775628695


@njit(cache=True)
def _std_norm_cdf_numba(z: float) -> float:
    """Cancellation-free standard normal CDF ``Phi(z)``."""
    return 0.5 * math.erfc(-z * _INV_SQRT2)


@njit(cache=True)
def _std_norm_pdf_numba(z: float) -> float:
    """Standard normal density ``phi(z)`` without underflow issues."""
    if abs(z) > 38.5:
        return 0.0
    return math.exp(-0.5 * z * z) / _SQRT_2PI


@njit(cache=True)
def _std_norm_loss_g_numba(z: float) -> float:
    """
    Standard normal upper/lower partial expectation ``G(z) = z * Phi(z) + phi(z) = E[(z - Z)^+]``
    for ``Z ~ N(0, 1)``, using an asymptotic Mills-ratio expansion for ``z < -8`` to avoid
    catastrophic cancellation in the far left tail.
    """
    if z < -38.5:
        return 0.0
    if z < -8.0:
        t = -z
        inv_t2 = 1.0 / (t * t)
        poly = inv_t2 * (1.0 - inv_t2 * (3.0 - inv_t2 * (15.0 - 105.0 * inv_t2)))
        val = _std_norm_pdf_numba(t) * poly
        return val if val > 0.0 else 0.0
    if z > 38.5:
        return z
    val = z * _std_norm_cdf_numba(z) + _std_norm_pdf_numba(z)
    return val if val > 0.0 else 0.0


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


# ======================================================================================
# Generalized Multi-Constraint Newsvendor Solver (A x <= b, x >= x_min, Case Packs,
# Shelf-Life Perishability, CLT Shelf-Life Demand, Hybrid HiGHS + Numba Lagrangian)
# ======================================================================================

_SLOT_NONE = 0
_SLOT_DISCRETE = 1
_SLOT_GAUSSIAN = 2
_SLOT_KNOTS = 3


class GaussianDemandDistribution(PredictiveDistribution):
    """
    Zero-rectified Gaussian predictive distribution ``D_+ = max(0, N(mu, sigma^2))``.

    Why it is needed
    ----------------
    1. **Central Limit Theorem (CLT) shelf-life demand**: When an item's shelf life ``L`` is
       long (``L >= clt_threshold``, e.g. 30–365 periods), convolving ``L`` discrete PMFs is
       unnecessary; summing the ``L`` period means and variances produces a ``GaussianDemandDistribution``
       in ``O(1)`` time whose expected spoilage ``E[(x - D_+)^+]`` evaluates analytically in ``O(1)``.
    2. **Standalone Gaussian newsvendor**: Allows callers of :func:`solve_constrained_newsvendor`
       to pass normal demand forecasts directly as first-class :class:`PredictiveDistribution` objects.
    """

    def __init__(self, mu: float, sigma: float):
        mu_f = float(mu)
        sig_f = float(sigma)
        if not math.isfinite(mu_f) or not math.isfinite(sig_f):
            raise ValueError(f"mu and sigma must be finite, got mu={mu!r}, sigma={sigma!r}.")
        if sig_f < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma!r}.")
        self.mu = mu_f
        self.sigma = sig_f
        self._g0 = float(_std_norm_loss_g_numba(-mu_f / sig_f)) if sig_f > 1e-12 else 0.0

    def __repr__(self) -> str:
        return f"GaussianDemandDistribution(mu={self.mu:.4f}, sigma={self.sigma:.4f})"

    def mean(self) -> float:
        """Analytical expected value ``E[max(0, N(mu, sigma^2))]``."""
        if self.sigma <= 1e-12:
            return max(0.0, self.mu)
        return float(self.mu + self.sigma * self._g0)

    def variance(self) -> float:
        """Analytical variance ``Var(max(0, N(mu, sigma^2)))``."""
        if self.sigma <= 1e-12:
            return 0.0
        alpha0 = -self.mu / self.sigma
        p_pos = float(_std_norm_cdf_numba(-alpha0))
        phi0 = float(_std_norm_pdf_numba(alpha0))
        e_x2 = (self.mu * self.mu + self.sigma * self.sigma) * p_pos + self.mu * self.sigma * phi0
        m = self.mean()
        return float(max(0.0, e_x2 - m * m))

    def quantile(self, q: list | np.ndarray | float) -> np.ndarray:
        """Evaluate ``F_{D_+}^{-1}(q) = max(0, mu + sigma * Phi^{-1}(q))``."""
        q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((q_arr < 0.0) | (q_arr > 1.0)):
            raise ValueError("Quantiles must lie between 0 and 1.")
        out = np.empty(q_arr.shape, dtype=np.float64)
        flat_q = q_arr.ravel()
        flat_out = out.ravel()
        for idx in range(len(flat_q)):
            qi = float(flat_q[idx])
            if qi <= 0.0:
                flat_out[idx] = 0.0
            elif self.sigma <= 1e-12:
                flat_out[idx] = max(0.0, self.mu)
            elif qi >= 1.0:
                flat_out[idx] = np.inf
            else:
                val = self.mu + self.sigma * float(_ndtri_scalar_numba(qi))
                flat_out[idx] = val if val > 0.0 else 0.0
        return out

    def cdf_at(self, x: list | np.ndarray | float) -> np.ndarray:
        """Evaluate ``P(D_+ <= x)`` at one or more values ``x``."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        out = np.empty(x_arr.shape, dtype=np.float64)
        flat_x = x_arr.ravel()
        flat_out = out.ravel()
        for idx in range(len(flat_x)):
            xi = float(flat_x[idx])
            if xi < 0.0:
                flat_out[idx] = 0.0
            elif self.sigma <= 1e-12:
                flat_out[idx] = 1.0 if xi >= max(0.0, self.mu) else 0.0
            else:
                flat_out[idx] = float(_std_norm_cdf_numba((xi - self.mu) / self.sigma))
        return out

    def expected_excess(self, x: float) -> float:
        """Analytical expected excess ``E[(x - D_+)^+]`` for ``x >= 0``."""
        xf = float(x)
        if xf <= 0.0:
            return 0.0
        if self.sigma <= 1e-12:
            return max(0.0, xf - max(0.0, self.mu))
        gz = float(_std_norm_loss_g_numba((xf - self.mu) / self.sigma))
        return float(self.sigma * max(0.0, gz - self._g0))

    def crps(self, y: float | list | np.ndarray) -> float | np.ndarray:
        """Closed-form censored-Gaussian CRPS (Thorarinsdottir & Gneiting, 2010) at threshold 0."""
        single = np.ndim(y) == 0
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.empty(len(y_arr), dtype=np.float64)
        if self.sigma <= 1e-12:
            m0 = max(0.0, self.mu)
            out[:] = np.abs(y_arr - m0)
            return float(out[0]) if single else out

        c = -self.mu / self.sigma
        phi_c = float(_std_norm_pdf_numba(c))
        cdf_c = float(_std_norm_cdf_numba(c))
        cdf_sqrt2_neg_c = float(_std_norm_cdf_numba(-math.sqrt(2.0) * c))
        const_tail = _INV_SQRT_PI * cdf_sqrt2_neg_c + c * (cdf_c * cdf_c) + 2.0 * cdf_c * phi_c

        for idx in range(len(y_arr)):
            yi = float(y_arr[idx])
            y_pos = yi if yi >= 0.0 else 0.0
            z = (y_pos - self.mu) / self.sigma
            cdf_z = float(_std_norm_cdf_numba(z))
            phi_z = float(_std_norm_pdf_numba(z))
            score = self.sigma * (z * (2.0 * cdf_z - 1.0) + 2.0 * phi_z - const_tail)
            if yi < 0.0:
                score += -yi
            out[idx] = max(0.0, score)
        return float(out[0]) if single else out

    def sample(self, size: int = 1, rng: np.random.Generator | int | None = None) -> np.ndarray:
        """Draw ``size`` samples from ``max(0, N(mu, sigma^2))``."""
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        if self.sigma <= 1e-12:
            return np.full(int(size), max(0.0, self.mu), dtype=np.float64)
        return np.maximum(0.0, gen.normal(loc=self.mu, scale=self.sigma, size=int(size)))


def _convolve_discrete_power(dist: DiscreteDistribution, n_copies: int) -> DiscreteDistribution:
    """Compute the ``n_copies``-fold convolution of ``dist`` in ``O(log n_copies)`` steps."""
    if n_copies <= 0:
        return DiscreteDistribution(np.array([1.0], dtype=np.float64), min_value=0)
    if n_copies == 1:
        return dist.copy()
    result: DiscreteDistribution | None = None
    base = dist
    rem = int(n_copies)
    while rem > 0:
        if rem & 1:
            result = base.copy() if result is None else (result + base)
        rem >>= 1
        if rem > 0:
            base = base + base
    assert result is not None
    return result


def _coerce_to_discrete_for_conv(dist: PredictiveDistribution, tol: float = DEFAULT_SUPPORT_TOL) -> DiscreteDistribution | None:
    """Convert ``dist`` to :class:`DiscreteDistribution` if exact discrete convolution is supported."""
    if isinstance(dist, DiscreteDistribution):
        return dist
    to_disc = getattr(dist, "to_discrete", None)
    if callable(to_disc):
        return to_disc()
    return None


def build_shelf_life_distribution(
    period_distributions: PredictiveDistribution | Sequence[PredictiveDistribution],
    shelf_life: int | float | None,
    *,
    fallback_distribution: PredictiveDistribution | None = None,
    clt_threshold: int = 30,
    tol: float = DEFAULT_SUPPORT_TOL,
) -> PredictiveDistribution | None:
    """
    Construct the **Demand During Shelf Life** distribution ``D^{(L)} = sum_{t=0}^{L-1} D_t``
    over ``L = shelf_life`` periods.

    Strategy
    --------
    - If ``shelf_life`` is ``None``, ``NaN``, ``<= 0``, or ``+inf``, returns ``None`` (non-perishable).
    - If ``1 <= L < clt_threshold`` and all active period/fallback distributions support discrete
      convolution (:class:`DiscreteDistribution` or :class:`ContinuousQuantileDistribution`),
      convolves the first ``min(H, L)`` horizon distributions and, when ``L > H``, adds the
      ``(L - H)``-fold binary-exponentiated convolution of ``fallback_distribution``.
    - If ``L >= clt_threshold`` (or any component distribution is continuous without discrete PMF
      conversion, such as :class:`GaussianDemandDistribution`), returns the ``O(1)`` Central Limit
      Theorem approximation :class:`GaussianDemandDistribution` matching the exact sum of means
      and variances across all ``L`` periods.
    """
    if shelf_life is None:
        return None
    sl_f = float(shelf_life)
    if math.isnan(sl_f) or math.isinf(sl_f) or sl_f <= 0.0:
        return None
    L = int(round(sl_f))
    if L <= 0:
        return None
    if int(clt_threshold) < 1:
        raise ValueError(f"clt_threshold must be >= 1, got {clt_threshold!r}.")

    if isinstance(period_distributions, PredictiveDistribution):
        horizons = [period_distributions]
        fb = period_distributions if fallback_distribution is None else fallback_distribution
    else:
        horizons = list(period_distributions)
        if len(horizons) == 0:
            raise ValueError("period_distributions must contain at least one distribution.")
        fb = fallback_distribution
        if fb is None and len(horizons) == 1:
            fb = horizons[0]

    H = len(horizons)
    if L > H and fb is None:
        raise ValueError(
            f"shelf_life ({L}) exceeds forecast horizon ({H}), and no 'fallback_distribution' was provided."
        )

    n_explicit = min(H, L)
    n_extra = max(0, L - H)

    use_clt = L >= int(clt_threshold)
    disc_horizons: list[DiscreteDistribution] = []
    disc_fb: DiscreteDistribution | None = None
    if not use_clt:
        for h in range(n_explicit):
            dh = _coerce_to_discrete_for_conv(horizons[h], tol=tol)
            if dh is None:
                use_clt = True
                break
            disc_horizons.append(dh)
        if not use_clt and n_extra > 0:
            assert fb is not None
            disc_fb = _coerce_to_discrete_for_conv(fb, tol=tol)
            if disc_fb is None:
                use_clt = True

    if use_clt:
        mu_sum = 0.0
        var_sum = 0.0
        for h in range(n_explicit):
            mu_sum += float(horizons[h].mean())
            var_sum += max(0.0, float(horizons[h].variance()))
        if n_extra > 0:
            assert fb is not None
            mu_sum += n_extra * float(fb.mean())
            var_sum += n_extra * max(0.0, float(fb.variance()))
        return GaussianDemandDistribution(mu=max(0.0, mu_sum), sigma=math.sqrt(max(0.0, var_sum)))

    acc = disc_horizons[0].copy()
    for h in range(1, n_explicit):
        acc = acc + disc_horizons[h]
    if n_extra > 0:
        assert disc_fb is not None
        acc = acc + _convolve_discrete_power(disc_fb, n_extra)
    return acc


def build_perishable_mixture_distribution(
    demand_distribution: PredictiveDistribution,
    shelf_life_distribution: PredictiveDistribution | tuple[float, float] | None,
    selling_price: float,
    purchase_cost: float,
    shortage_penalty: float = 0.0,
    salvage_value: float = 0.0,
    holding_cost: float = 0.0,
    *,
    max_support: int | None = None,
) -> PredictiveDistribution:
    """
    Transform a two-distribution **perishable** newsvendor objective into an algebraically
    equivalent **single-distribution** newsvendor via the economically weighted mixture CDF:

        H_i(x) = (a_i * F_{D_i}(x) + b_i * F_{D_i^{SL}}(x)) / (a_i + b_i),

    where ``a_i = max(0, C_{u,i} + h_i)``, ``b_i = c_i - v_i > 0``, and ``C_{u,i} = p_i - c_i + shortage_penalty``.

    Because ``(a_i + b_i) E[(x - Z_i)^+] = a_i E[(x - D_i)^+] + b_i E[(x - D_i^{SL})^+]`` for ``Z_i ~ H_i``,
    solving a standard non-perishable newsvendor on ``Z_i`` with the **exact same**
    ``(selling_price, purchase_cost, shortage_penalty, salvage_value, holding_cost)`` has the exact
    same marginal derivative ``f_i'(x)`` at every ``x >= 0`` (differing in objective level only by
    the constant ``C_{u,i} * (E[Z_i] - E[D_i])``) and reduces single-item optimality to a single
    generalized critical-fractile inversion:

        x_i*(lambda) = H_i^{-1}(clip((C_{u,i} - gamma_i(lambda)) / (a_i + b_i), 0, 1)).

    When ``max_support`` is provided for discrete distributions (e.g., ``int(x_unc_i) + 1``), any
    mixture probability mass above ``max_support`` is collapsed onto ``max_support`` without
    altering ``H_i(x)`` or ``E[(x - Z_i)^+]`` on ``[0, max_support]``.
    """
    sp = float(selling_price)
    pc = float(purchase_cost)
    sh = float(shortage_penalty)
    sv = float(salvage_value)
    hc = float(holding_cost)
    if sp <= 0.0:
        raise ValueError("selling_price must be strictly positive.")
    if pc <= 0.0:
        raise ValueError("purchase_cost must be strictly positive.")
    if sh < 0.0:
        raise ValueError("shortage_penalty must be non-negative.")
    if hc < 0.0:
        raise ValueError("holding_cost must be non-negative.")
    if sv >= pc:
        raise ValueError("salvage_value must be strictly less than purchase_cost.")

    if shelf_life_distribution is None:
        return demand_distribution

    sl_dist: PredictiveDistribution
    if isinstance(shelf_life_distribution, tuple):
        sl_dist = GaussianDemandDistribution(mu=float(shelf_life_distribution[0]), sigma=float(shelf_life_distribution[1]))
    else:
        sl_dist = shelf_life_distribution

    cu = sp - pc + sh
    a_w = max(0.0, cu + hc)
    b_w = pc - sv
    tot_w = a_w + b_w
    if tot_w <= 0.0 or b_w <= 0.0:
        return demand_distribution
    w1 = a_w / tot_w
    w2 = b_w / tot_w

    if (
        isinstance(demand_distribution, DiscreteDistribution)
        and isinstance(sl_dist, DiscreteDistribution)
        and demand_distribution.bin_size == sl_dist.bin_size
        and ((sl_dist.min - demand_distribution.min) % demand_distribution.bin_size == 0)
    ):
        bs = int(demand_distribution.bin_size)
        min_v = min(int(demand_distribution.min), int(sl_dist.min))
        max_d = int(demand_distribution.min) + (len(demand_distribution.pmf) - 1) * bs
        max_s = int(sl_dist.min) + (len(sl_dist.pmf) - 1) * bs
        max_v = max(max_d, max_s)
        if max_support is not None:
            cap_v = min_v + max(0, int(math.ceil((int(max_support) - min_v) / bs))) * bs
            max_v = min(max_v, max(min_v, cap_v))

        n_bins = (max_v - min_v) // bs + 1
        pmf_mix = np.zeros(n_bins, dtype=np.float64)

        off_d = (int(demand_distribution.min) - min_v) // bs
        end_d = min(n_bins - off_d, len(demand_distribution.pmf))
        if end_d > 0:
            pmf_mix[off_d : off_d + end_d] += w1 * demand_distribution.pmf[:end_d]
        if end_d < len(demand_distribution.pmf):
            pmf_mix[-1] += w1 * float(np.sum(demand_distribution.pmf[end_d:]))

        off_s = (int(sl_dist.min) - min_v) // bs
        end_s = min(n_bins - off_s, len(sl_dist.pmf))
        if end_s > 0:
            pmf_mix[off_s : off_s + end_s] += w2 * sl_dist.pmf[:end_s]
        if end_s < len(sl_dist.pmf):
            pmf_mix[-1] += w2 * float(np.sum(sl_dist.pmf[end_s:]))

        s_tot = float(np.sum(pmf_mix))
        if s_tot > 0.0:
            pmf_mix /= s_tot
        else:
            pmf_mix[0] = 1.0
        return DiscreteDistribution(pmf_mix, min_v, bs)

    # Mixed discrete+continuous (e.g. Discrete DDLT + CLT Gaussian shelf life) or continuous+continuous:
    (
        pt, _pm, pq, pcdf, _pkp, pdoff, pdlen, pdmin, pdbin, pgmu, pgsig, _pgg0, pkx, pkcdf, _pkint, pkoff, pklen
    ) = _pack_distribution_slots([demand_distribution])
    (
        st, _sm, sq, scdf, _skp, sdoff, sdlen, sdmin, sdbin, sgmu, sgsig, _sgg0, skx, skcdf, _skint, skoff, sklen
    ) = _pack_distribution_slots([sl_dist])

    x_hi = float(max(pq[0], sq[0], 1.0))
    if max_support is not None:
        x_hi = min(x_hi, max(1.0, float(max_support)))

    base_grid = np.linspace(0.0, x_hi, 513, dtype=np.float64)
    if isinstance(demand_distribution, DiscreteDistribution) and x_hi <= 2048.0:
        bs_f = float(demand_distribution.bin_size)
        k_pts = np.arange(0.0, x_hi + bs_f, bs_f, dtype=np.float64)
        # Include left/right neighborhoods around discrete atoms so step jumps are captured sharply:
        eps_k = 1e-6 * bs_f
        x_grid = np.unique(np.clip(np.concatenate([base_grid, np.maximum(0.0, k_pts - eps_k), k_pts]), 0.0, x_hi + bs_f))
    else:
        x_grid = base_grid

    h_vals = np.empty(len(x_grid), dtype=np.float64)
    for idx_g, xv in enumerate(x_grid):
        c1 = _eval_slot_cdf_numba(
            float(xv), int(pt[0]), pcdf, int(pdoff[0]), int(pdlen[0]), int(pdmin[0]), int(pdbin[0]),
            float(pgmu[0]), float(pgsig[0]), pkx, pkcdf, int(pkoff[0]), int(pklen[0]),
        )
        c2 = _eval_slot_cdf_numba(
            float(xv), int(st[0]), scdf, int(sdoff[0]), int(sdlen[0]), int(sdmin[0]), int(sdbin[0]),
            float(sgmu[0]), float(sgsig[0]), skx, skcdf, int(skoff[0]), int(sklen[0]),
        )
        h_vals[idx_g] = np.clip(w1 * c1 + w2 * c2, 0.0, 1.0)
    h_vals = np.maximum.accumulate(h_vals)

    tau_levels = np.unique(
        np.concatenate(
            [
                np.linspace(0.001, 0.05, 25),
                np.linspace(0.05, 0.95, 181),
                np.linspace(0.95, 0.9995, 50),
            ]
        )
    )
    q_idx = np.searchsorted(h_vals, tau_levels, side="left")
    q_idx = np.clip(q_idx, 0, len(x_grid) - 1)
    q_vals = np.empty(len(tau_levels), dtype=np.float64)
    for k_i, idx_r in enumerate(q_idx):
        tau = tau_levels[k_i]
        if idx_r == 0 or h_vals[idx_r] <= h_vals[idx_r - 1] + 1e-12:
            q_vals[k_i] = x_grid[idx_r]
        else:
            frac = (tau - h_vals[idx_r - 1]) / (h_vals[idx_r] - h_vals[idx_r - 1])
            q_vals[k_i] = x_grid[idx_r - 1] + np.clip(frac, 0.0, 1.0) * (x_grid[idx_r] - x_grid[idx_r - 1])
    q_vals = np.maximum.accumulate(np.maximum(0.0, q_vals))
    from opti_stock.distributions.quantile import ContinuousQuantileDistribution

    return ContinuousQuantileDistribution(tau_levels, q_vals)


@njit(cache=True)
def _hurdle_glm_single_moments_numba(
    mu: float,
    alpha: float,
    use_hurdle: bool,
    pi: float,
    lam: float,
) -> tuple[float, float]:
    """Exact single-period ``(mean, variance)`` for Poisson/NB2 or Hurdle Poisson/NB2."""
    if not use_hurdle or math.isnan(pi):
        m = mu if mu > 0.0 else 0.0
        if m <= 0.0:
            return 0.0, 0.0
        a = alpha if (not math.isnan(alpha) and alpha > 0.0) else 0.0
        return m, m * (1.0 + a * m)

    if not (pi > 0.0):
        return 0.0, 0.0
    p_pos = pi if pi <= 1.0 else 1.0
    if not (lam > 1e-12):
        return p_pos, p_pos * (1.0 - p_pos)

    a = alpha if (not math.isnan(alpha) and alpha > 0.0) else 0.0
    if a > 0.0:
        n_nb = 1.0 / a
        p_nb = 1.0 / (1.0 + lam * a)
        p0 = math.exp(n_nb * math.log(p_nb))
    else:
        p0 = math.exp(-lam)

    one_minus_p0 = 1.0 - p0
    if one_minus_p0 <= 1e-15:
        return p_pos, p_pos * (1.0 - p_pos)

    scale = p_pos / one_minus_p0
    mean_y = scale * lam
    e_base_sq = lam * (1.0 + a * lam) + lam * lam
    e_y_sq = scale * e_base_sq
    var_y = e_y_sq - mean_y * mean_y
    return mean_y, (var_y if var_y > 0.0 else 0.0)


@njit(parallel=True, cache=True)
def _quantiles_to_moments_3d_numba(
    levels: np.ndarray,
    q_matrix: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact discrete reconstructed ``(mean, var)`` for ``q_matrix`` of shape ``(R, H, K)``."""
    n_rows, horizon, _ = q_matrix.shape
    means = np.empty((n_rows, horizon), dtype=np.float64)
    variances = np.empty((n_rows, horizon), dtype=np.float64)
    for r in prange(n_rows):
        for h in range(horizon):
            pmf, min_val = _quantiles_to_pmf_numba(levels, q_matrix[r, h], tol, -1)
            m = 0.0
            for j in range(len(pmf)):
                m += (min_val + j) * pmf[j]
            v = 0.0
            for j in range(len(pmf)):
                diff = (min_val + j) - m
                v += diff * diff * pmf[j]
            means[r, h] = m
            variances[r, h] = v
    return means, variances


def _resolve_shelf_life_array(
    df: pd.DataFrame,
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None,
) -> np.ndarray:
    """Resolve per-row integer shelf life ``L_i`` (``0`` denotes non-perishable)."""
    n = len(df)
    if shelf_life is None:
        return np.zeros(n, dtype=np.int64)
    if isinstance(shelf_life, str):
        if shelf_life not in df.columns:
            raise ValueError(f"shelf_life column {shelf_life!r} not found in DataFrame.")
        raw = pd.to_numeric(df[shelf_life], errors="coerce").to_numpy(dtype=np.float64)
    elif np.ndim(shelf_life) == 0:
        raw = np.full(n, float(shelf_life), dtype=np.float64)  # type: ignore[arg-type]
    else:
        arr = np.asarray(shelf_life, dtype=object)
        if len(arr) != n:
            raise ValueError(f"shelf_life length mismatch: expected {n}, got {len(arr)}.")
        raw = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float64)

    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        v = raw[i]
        if math.isfinite(v) and v > 0.0:
            out[i] = int(round(v))
    return out


def _fallback_moments_for_rows(df: pd.DataFrame, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Cached exact analytical ``(mean, variance)`` of each row's historical ``best_fit`` fallback."""
    from opti_stock.distributions.discrete import SUPPORTED_DISTRS

    cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
    if "best_fit" not in df.columns:
        raise ValueError(
            "Shelf life exceeds forecast horizon, and fallback column 'best_fit' is missing from DataFrame."
        )
    present = [c for c in cols if c in df.columns]
    vals = df[present].to_numpy(dtype=object)
    cache: dict[tuple, tuple[float, float]] = {}
    mu_fb = np.empty(len(df), dtype=np.float64)
    var_fb = np.empty(len(df), dtype=np.float64)
    for i, row in enumerate(vals):
        key = tuple(None if pd.isna(v) else v for v in row)
        hit = cache.get(key)
        if hit is None:
            if key[0] is None:
                raise ValueError(
                    f"Row {i} has shelf life exceeding forecast horizon, but 'best_fit' is missing/NaN."
                )
            d_name = str(key[0])
            params = tuple(float(v) for v in key[1:] if v is not None)
            if d_name == "hurdle_poisson":
                loc_v = params[2] if len(params) >= 3 else 0.0
                m_h, v_h = _hurdle_glm_single_moments_numba(0.0, 0.0, True, params[0], params[1])
                hit = (max(0.0, float(loc_v + m_h)), max(0.0, float(v_h)))
            elif d_name == "hurdle_nbinom":
                loc_v = params[3] if len(params) >= 4 else 0.0
                m_h, v_h = _hurdle_glm_single_moments_numba(0.0, params[2], True, params[0], params[1])
                hit = (max(0.0, float(loc_v + m_h)), max(0.0, float(v_h)))
            elif d_name in SUPPORTED_DISTRS and hasattr(SUPPORTED_DISTRS[d_name], "stats"):
                m_s, v_s = SUPPORTED_DISTRS[d_name].stats(*params, moments="mv")
                hit = (max(0.0, float(m_s)), max(0.0, float(v_s)))
            else:
                d = DiscreteDistribution.from_parametric(d_name, params, tol=tol)
                hit = (float(d.mean()), max(0.0, float(d.variance())))
            cache[key] = hit
        mu_fb[i] = hit[0]
        var_fb[i] = hit[1]
    return mu_fb, var_fb


def compute_shelf_life_demand(
    df: pd.DataFrame,
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None,
    *,
    forecaster: Any | None = None,
    target_cols: list[str] | None = None,
    quantiles: Sequence[float] | np.ndarray | None = None,
    clt_threshold: int = 30,
    out_col: str = "shelf_life_distribution",
    period_dist_col: str | None = None,
    tol: float = DEFAULT_SUPPORT_TOL,
) -> pd.DataFrame:
    """
    Attach per-row **Demand During Shelf Life** distributions ``D_i^{(L_i)}`` to ``df[out_col]``.

    How it works
    ------------
    1. Rows with non-positive / ``None`` / ``NaN`` / ``+inf`` shelf life receive ``None`` (non-perishable).
    2. Rows with ``1 <= L_i < clt_threshold`` use exact discrete convolution over the forecast
       horizons ``0 .. min(H, L_i) - 1`` plus ``max(0, L_i - H)`` copies of the SKU's historical
       ``best_fit`` fallback distribution (via :class:`DDLTCalculator` with ``cycle_time=0`` for
       multi-horizon GLM/Hurdle/Quantile columns, or :func:`build_shelf_life_distribution`).
    3. Rows with ``L_i >= clt_threshold`` use the ``O(1)`` Central Limit Theorem approximation
       (:class:`GaussianDemandDistribution`), summing exact horizon means/variances and
       ``(L_i - H) * (mu_best_fit, var_best_fit)`` without running ``L_i``-fold convolutions.
    """
    if int(clt_threshold) < 1:
        raise ValueError(f"clt_threshold must be >= 1, got {clt_threshold!r}.")

    result = df.copy()
    n_rows = len(result)
    if n_rows == 0:
        result[out_col] = pd.Series(dtype=object)
        return result

    sl_arr = _resolve_shelf_life_array(result, shelf_life)
    out_list: list[PredictiveDistribution | None] = [None] * n_rows
    if not np.any(sl_arr > 0):
        result[out_col] = out_list
        return result

    # 1. Discover forecast schema from `forecaster`, `df.attrs["forecast_schema"]`, or column names:
    if target_cols is None:
        if forecaster is not None and hasattr(forecaster, "target_cols") and forecaster.target_cols:
            target_cols = list(forecaster.target_cols)
        else:
            schema = result.attrs.get("forecast_schema")
            if schema is not None and getattr(schema, "target_cols", None):
                target_cols = list(schema.target_cols)
            else:
                mu_cands = [
                    c[:-3]
                    for c in result.columns
                    if c.startswith("target_t_plus_") and c.endswith("_mu")
                ]
                if mu_cands:
                    mu_cands.sort(key=lambda s: int(s.split("target_t_plus_")[1]))
                    target_cols = mu_cands
                else:
                    q_prefixes: set[str] = set()
                    for c in result.columns:
                        if c.startswith("target_t_plus_") and "_q0." in c:
                            q_prefixes.add(c.split("_q")[0])
                    if q_prefixes:
                        target_cols = sorted(
                            q_prefixes, key=lambda s: int(s.split("target_t_plus_")[1])
                        )

    if quantiles is None:
        if forecaster is not None and getattr(forecaster, "quantiles", None) is not None:
            quantiles = list(forecaster.quantiles)
        else:
            schema = result.attrs.get("forecast_schema")
            if schema is not None and getattr(schema, "quantiles", None):
                quantiles = list(schema.quantiles)
            elif target_cols:
                t0_pref = f"{target_cols[0]}_q"
                q_found = [
                    float(c[len(t0_pref) :])
                    for c in result.columns
                    if c.startswith(t0_pref)
                ]
                if len(q_found) >= 2:
                    quantiles = sorted(q_found)

    has_glm = bool(
        target_cols
        and all(f"{t}_mu" in result.columns and f"{t}_alpha" in result.columns for t in target_cols)
    )
    has_quantiles = bool(
        not has_glm
        and target_cols
        and quantiles is not None
        and len(quantiles) >= 2
    )

    active_mask = sl_arr > 0
    conv_mask = active_mask & (sl_arr < int(clt_threshold))
    clt_mask = active_mask & (sl_arr >= int(clt_threshold))

    if has_glm:
        assert target_cols is not None
        H = len(target_cols)
        mu_cols = [f"{t}_mu" for t in target_cols]
        alpha_cols = [f"{t}_alpha" for t in target_cols]
        pi_cols = [f"{t}_pi" for t in target_cols]
        lam_cols = [f"{t}_lambda" for t in target_cols]
        use_hurdle = all(c in result.columns for c in pi_cols + lam_cols) and not bool(
            result[lam_cols].isna().all().all()
        )
        dummy_lt = DiscreteDistribution(np.array([1.0], dtype=np.float64), min_value=1)
        calc = DDLTCalculator(dummy_lt, cycle_time=0, tol=tol)
        for L_val in np.unique(sl_arr[conv_mask]):
            pos_idx = np.flatnonzero(sl_arr == L_val)
            sub = result.iloc[pos_idx].copy()
            if int(L_val) > H and "best_fit" in sub.columns:
                for p_col in ("distr_param_0", "distr_param_1", "distr_param_2"):
                    if p_col not in sub.columns:
                        sub[p_col] = np.nan
            lt_det = DiscreteDistribution(np.array([1.0], dtype=np.float64), min_value=int(L_val))
            conv_df = calc.from_glm_group(
                sub,
                lead_time=lt_det,
                target_cols=target_cols,
                glm_mu_cols=mu_cols,
                glm_alpha_cols=alpha_cols,
                glm_pi_cols=pi_cols if use_hurdle else None,
                glm_lambda_cols=lam_cols if use_hurdle else None,
                use_hurdle=use_hurdle,
                return_distribution=True,
                pred_first_period=False,
            )
            dists = conv_df["demand_distribution"].tolist()
            for k_pos, d_obj in zip(pos_idx, dists):
                out_list[int(k_pos)] = d_obj

        if np.any(clt_mask):
            clt_pos = np.flatnonzero(clt_mask)
            sub_clt = result.iloc[clt_pos]
            mu_mat = sub_clt[mu_cols].to_numpy(dtype=np.float64)
            al_mat = sub_clt[alpha_cols].to_numpy(dtype=np.float64)
            pi_mat = sub_clt[pi_cols].to_numpy(dtype=np.float64) if use_hurdle else np.empty((0, 0))
            la_mat = sub_clt[lam_cols].to_numpy(dtype=np.float64) if use_hurdle else np.empty((0, 0))
            needs_fb = bool(np.max(sl_arr[clt_pos]) > H)
            if needs_fb:
                fb_mu, fb_var = _fallback_moments_for_rows(sub_clt, tol=tol)
            else:
                fb_mu = np.zeros(len(clt_pos), dtype=np.float64)
                fb_var = np.zeros(len(clt_pos), dtype=np.float64)

            for r_local, r_global in enumerate(clt_pos):
                L_i = int(sl_arr[r_global])
                n_exp = min(H, L_i)
                m_tot = 0.0
                v_tot = 0.0
                for h in range(n_exp):
                    pi_v = float(pi_mat[r_local, h]) if use_hurdle else np.nan
                    la_v = float(la_mat[r_local, h]) if use_hurdle else 0.0
                    mh, vh = _hurdle_glm_single_moments_numba(
                        float(mu_mat[r_local, h]),
                        float(al_mat[r_local, h]),
                        use_hurdle,
                        pi_v,
                        la_v,
                    )
                    m_tot += mh
                    v_tot += vh
                if L_i > H:
                    extra = L_i - H
                    m_tot += extra * float(fb_mu[r_local])
                    v_tot += extra * float(fb_var[r_local])
                out_list[int(r_global)] = GaussianDemandDistribution(
                    mu=max(0.0, m_tot), sigma=math.sqrt(max(0.0, v_tot))
                )

        result[out_col] = out_list
        return result

    if has_quantiles:
        from opti_stock.distributions.quantile import validate_quantile_levels
        from opti_stock.models.contracts import quantile_col_name

        assert target_cols is not None and quantiles is not None
        levels = validate_quantile_levels(list(quantiles))
        H = len(target_cols)
        dummy_lt = DiscreteDistribution(np.array([1.0], dtype=np.float64), min_value=1)
        calc = DDLTCalculator(dummy_lt, cycle_time=0, tol=tol)
        for L_val in np.unique(sl_arr[conv_mask]):
            pos_idx = np.flatnonzero(sl_arr == L_val)
            sub = result.iloc[pos_idx].copy()
            if int(L_val) > H and "best_fit" in sub.columns:
                for p_col in ("distr_param_0", "distr_param_1", "distr_param_2"):
                    if p_col not in sub.columns:
                        sub[p_col] = np.nan
            lt_det = DiscreteDistribution(np.array([1.0], dtype=np.float64), min_value=int(L_val))
            conv_df = calc.from_quantiles_group(
                sub,
                lead_time=lt_det,
                target_cols=target_cols,
                quantiles=levels,
                return_distribution=True,
                pred_first_period=False,
            )
            dists = conv_df["demand_distribution"].tolist()
            for k_pos, d_obj in zip(pos_idx, dists):
                out_list[int(k_pos)] = d_obj

        if np.any(clt_mask):
            clt_pos = np.flatnonzero(clt_mask)
            sub_clt = result.iloc[clt_pos]
            q_cols = [quantile_col_name(t, q) for t in target_cols for q in levels]
            q_mat = np.ascontiguousarray(
                sub_clt[q_cols].to_numpy(dtype=np.float64).reshape(len(clt_pos), H, len(levels))
            )
            h_means, h_vars = _quantiles_to_moments_3d_numba(levels, q_mat, float(tol))
            needs_fb = bool(np.max(sl_arr[clt_pos]) > H)
            if needs_fb:
                fb_mu, fb_var = _fallback_moments_for_rows(sub_clt, tol=tol)
            else:
                fb_mu = np.zeros(len(clt_pos), dtype=np.float64)
                fb_var = np.zeros(len(clt_pos), dtype=np.float64)

            for r_local, r_global in enumerate(clt_pos):
                L_i = int(sl_arr[r_global])
                n_exp = min(H, L_i)
                m_tot = float(np.sum(h_means[r_local, :n_exp]))
                v_tot = float(np.sum(h_vars[r_local, :n_exp]))
                if L_i > H:
                    extra = L_i - H
                    m_tot += extra * float(fb_mu[r_local])
                    v_tot += extra * float(fb_var[r_local])
                out_list[int(r_global)] = GaussianDemandDistribution(
                    mu=max(0.0, m_tot), sigma=math.sqrt(max(0.0, v_tot))
                )

        result[out_col] = out_list
        return result

    # 2. Fallback: explicit per-period distribution column or historical `best_fit` parameters:
    eff_pcol = period_dist_col
    if eff_pcol is None and "period_distribution" in result.columns:
        eff_pcol = "period_distribution"

    if eff_pcol is not None:
        if eff_pcol not in result.columns:
            raise ValueError(f"period_dist_col {eff_pcol!r} not found in DataFrame.")
        p_dists = result[eff_pcol].tolist()
        for idx in np.flatnonzero(active_mask):
            i = int(idx)
            out_list[i] = build_shelf_life_distribution(
                p_dists[i],
                int(sl_arr[i]),
                clt_threshold=clt_threshold,
                tol=tol,
            )
        result[out_col] = out_list
        return result

    if "best_fit" in result.columns:
        cols = [c for c in ("best_fit", "distr_param_0", "distr_param_1", "distr_param_2") if c in result.columns]
        vals = result[cols].to_numpy(dtype=object)
        base_cache: dict[tuple, DiscreteDistribution] = {}
        sl_cache: dict[tuple, PredictiveDistribution | None] = {}
        for idx in np.flatnonzero(active_mask):
            i = int(idx)
            L_i = int(sl_arr[i])
            key = tuple(None if pd.isna(v) else v for v in vals[i])
            sl_key = (key, L_i)
            if sl_key not in sl_cache:
                base_d = base_cache.get(key)
                if base_d is None:
                    if key[0] is None:
                        raise ValueError(f"Row {i} requires shelf-life demand, but 'best_fit' is NaN.")
                    params = tuple(v for v in key[1:] if v is not None)
                    base_d = DiscreteDistribution.from_parametric(str(key[0]), params, tol=tol)
                    base_cache[key] = base_d
                sl_cache[sl_key] = build_shelf_life_distribution(
                    base_d, L_i, clt_threshold=clt_threshold, tol=tol
                )
            out_list[i] = sl_cache[sl_key]
        result[out_col] = out_list
        return result

    raise ValueError(
        "compute_shelf_life_demand requires multi-horizon GLM columns (<target>_mu/<target>_alpha), "
        "quantile columns (<target>_q<tau>), 'period_dist_col', or historical 'best_fit' columns."
    )


@dataclass
class NewsvendorResult:
    """
    Structured solution returned by :func:`solve_constrained_newsvendor`.

    Attributes
    ----------
    x : np.ndarray
        Optimal target inventory vector of length ``N`` (`int64` on integer/case-pack grids,
        `float64` in continuous mode or `NaN` when ``is_feasible=False``).
    status : {"optimal", "infeasible"}
        Solver termination status.
    is_feasible : bool
        ``True`` if a solution satisfying ``A @ x <= b`` and ``x_min <= x <= x_max`` exists.
    expected_cost : float
        Total expected newsvendor underage + holding + overage/spoilage cost ``sum_i f_i(x_i)``
        evaluated on the exact distributions (`NaN` if infeasible).
    expected_profit : float
        Total expected economic profit ``sum_i (p_i - c_i) E[D_i] - expected_cost`` (`NaN` if infeasible).
    dual_variables : np.ndarray
        Non-negative shadow-price vector ``lambda`` of length ``M`` associated with ``A @ x <= b``.
    constraint_lhs : np.ndarray
        Resource usage vector ``A @ x`` of length ``M`` (evaluated at ``x_lb`` when box-feasible
        but capacity-infeasible, or ``NaN`` when box-infeasible).
    constraint_slack : np.ndarray
        Remaining capacity vector ``b - A @ x`` of length ``M``.
    max_violation : float
        ``max(0.0, max_m(A_m x - b_m))`` (strictly ``> 0`` when capacity-infeasible).
    method_used : str
        Algorithmic path executed (e.g. ``"unconstrained"``, ``"bisection_1d"``,
        ``"oda"``, ``"highs_lp"``, ``"highs_milp"``).
    message : str
        Human-readable diagnostic summary.
    dual_lower_bound : float
        Certified Lagrangian dual lower bound ``D(lambda^*) <= F(x^*)`` on ``expected_cost``
        (Perakis, Singhvi & Spantidakis, 2020, Remark 1; ``NaN`` if infeasible).
    optimality_gap : float
        Certified relative duality gap ``max(0, expected_cost - dual_lower_bound) / max(1, |expected_cost|)``
        (``0.0`` when strong duality holds; ``NaN`` if infeasible).
    """

    x: np.ndarray
    status: str
    is_feasible: bool
    expected_cost: float
    dual_variables: np.ndarray
    constraint_lhs: np.ndarray
    constraint_slack: np.ndarray
    max_violation: float
    method_used: str
    expected_profit: float = float("nan")
    message: str = ""
    dual_lower_bound: float = float("nan")
    optimality_gap: float = float("nan")


def _pack_distribution_slots(
    dists: Sequence[PredictiveDistribution | tuple[float, float] | None],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Pack a heterogeneous sequence of ``N`` :class:`PredictiveDistribution` objects (or ``None``)
    into flat contiguous arrays for zero-overhead compiled Numba evaluation.
    """
    n = len(dists)
    tags = np.zeros(n, dtype=np.int64)
    means = np.zeros(n, dtype=np.float64)
    q9995 = np.zeros(n, dtype=np.float64)

    # Discrete CSR buffers:
    disc_offsets = np.zeros(n, dtype=np.int64)
    disc_lengths = np.zeros(n, dtype=np.int64)
    disc_mins = np.zeros(n, dtype=np.int64)
    disc_bins = np.ones(n, dtype=np.int64)
    cdf_chunks: list[np.ndarray] = []
    kpmf_chunks: list[np.ndarray] = []
    disc_cursor = 0

    # Gaussian buffers:
    gauss_mu = np.zeros(n, dtype=np.float64)
    gauss_sigma = np.zeros(n, dtype=np.float64)
    gauss_g0 = np.zeros(n, dtype=np.float64)

    # Continuous piecewise-linear CDF knot CSR buffers:
    knot_offsets = np.zeros(n, dtype=np.int64)
    knot_lengths = np.zeros(n, dtype=np.int64)
    kx_chunks: list[np.ndarray] = []
    kcdf_chunks: list[np.ndarray] = []
    kint_chunks: list[np.ndarray] = []
    knot_cursor = 0

    for i, d in enumerate(dists):
        if d is None:
            tags[i] = _SLOT_NONE
            continue

        if isinstance(d, tuple) and len(d) == 2:
            d = GaussianDemandDistribution(float(d[0]), float(d[1]))

        if isinstance(d, DiscreteDistribution):
            if d.min < 0:
                raise ValueError(f"Demand distribution at index {i} has negative minimum support ({d.min}).")
            tags[i] = _SLOT_DISCRETE
            pmf = np.asarray(d.pmf, dtype=np.float64)
            ln = len(pmf)
            sup = int(d.min) + int(d.bin_size) * np.arange(ln, dtype=np.float64)
            cdf = np.maximum.accumulate(np.cumsum(pmf))
            if cdf[-1] > 0.0:
                cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
            kpmf = np.cumsum(sup * pmf)
            means[i] = float(kpmf[-1])
            q9995[i] = float(sup[-1])
            disc_offsets[i] = disc_cursor
            disc_lengths[i] = ln
            disc_mins[i] = int(d.min)
            disc_bins[i] = int(d.bin_size)
            cdf_chunks.append(np.ascontiguousarray(cdf, dtype=np.float64))
            kpmf_chunks.append(np.ascontiguousarray(kpmf, dtype=np.float64))
            disc_cursor += ln
        elif isinstance(d, GaussianDemandDistribution):
            tags[i] = _SLOT_GAUSSIAN
            gauss_mu[i] = float(d.mu)
            gauss_sigma[i] = float(d.sigma)
            gauss_g0[i] = float(d._g0)
            means[i] = float(d.mean())
            q9995[i] = float(np.atleast_1d(d.quantile(0.9995))[0])
        elif isinstance(d, PredictiveDistribution):
            tags[i] = _SLOT_KNOTS
            knots_tau = getattr(d, "_knots_tau", None)
            knots_q = getattr(d, "_knots_q", None)
            theta = getattr(d, "theta", None)
            tol_d = float(getattr(d, "tol", 1e-4))
            if knots_tau is not None and knots_q is not None:
                tau_last = float(knots_tau[-1])
                if theta is not None and float(theta) > 0.0 and tol_d < 1.0 - tau_last:
                    tail_taus = 1.0 - np.geomspace(1.0 - tau_last, tol_d, 33)[1:]
                    u_grid = np.concatenate([knots_tau, tail_taus])
                else:
                    u_grid = np.asarray(knots_tau, dtype=np.float64)
                x_raw = np.maximum(0.0, np.atleast_1d(d.quantile(u_grid)).astype(np.float64))
                cdf_raw = np.clip(u_grid / max(1e-12, float(u_grid[-1])), 0.0, 1.0)
            else:
                u_grid = np.concatenate(
                    [np.linspace(0.0, 0.95, 96, endpoint=False), np.linspace(0.95, 0.9995, 33)]
                )
                x_raw = np.maximum(0.0, np.atleast_1d(d.quantile(u_grid)).astype(np.float64))
                cdf_raw = np.clip(np.atleast_1d(d.cdf_at(x_raw)).astype(np.float64), 0.0, 1.0)
                cdf_raw[-1] = 1.0

            # Deduplicate identical x knots keeping highest CDF (right-continuous CDF):
            if x_raw[0] > 0.0:
                x_raw = np.concatenate(([0.0], x_raw))
                cdf_raw = np.concatenate(([0.0], cdf_raw))
            kx_list = [float(x_raw[0])]
            kc_list = [float(cdf_raw[0])]
            for xi, ci in zip(x_raw[1:], cdf_raw[1:]):
                xf = float(xi)
                cf = max(kc_list[-1], float(ci))
                if xf <= kx_list[-1] + 1e-12:
                    kc_list[-1] = cf
                else:
                    kx_list.append(xf)
                    kc_list.append(cf)
            kc_list[-1] = 1.0
            kx_arr = np.asarray(kx_list, dtype=np.float64)
            kc_arr = np.asarray(kc_list, dtype=np.float64)
            kint_arr = np.zeros(len(kx_arr), dtype=np.float64)
            for j in range(len(kx_arr) - 1):
                dx = kx_arr[j + 1] - kx_arr[j]
                kint_arr[j + 1] = kint_arr[j] + 0.5 * (kc_arr[j] + kc_arr[j + 1]) * dx

            # Consistent mean E[D] = x_max - int_0^{x_max} F(t) dt:
            means[i] = max(0.0, float(kx_arr[-1] - kint_arr[-1]))
            q9995[i] = float(kx_arr[-1])
            knot_offsets[i] = knot_cursor
            knot_lengths[i] = len(kx_arr)
            kx_chunks.append(kx_arr)
            kcdf_chunks.append(kc_arr)
            kint_chunks.append(kint_arr)
            knot_cursor += len(kx_arr)
        else:
            raise TypeError(
                f"Expected PredictiveDistribution (or None) at index {i}, got {type(d).__name__}."
            )

    cdf_flat = np.concatenate(cdf_chunks) if cdf_chunks else np.empty(0, dtype=np.float64)
    kpmf_flat = np.concatenate(kpmf_chunks) if kpmf_chunks else np.empty(0, dtype=np.float64)
    kx_flat = np.concatenate(kx_chunks) if kx_chunks else np.empty(0, dtype=np.float64)
    kcdf_flat = np.concatenate(kcdf_chunks) if kcdf_chunks else np.empty(0, dtype=np.float64)
    kint_flat = np.concatenate(kint_chunks) if kint_chunks else np.empty(0, dtype=np.float64)

    return (
        tags,
        means,
        q9995,
        cdf_flat,
        kpmf_flat,
        disc_offsets,
        disc_lengths,
        disc_mins,
        disc_bins,
        gauss_mu,
        gauss_sigma,
        gauss_g0,
        kx_flat,
        kcdf_flat,
        kint_flat,
        knot_offsets,
        knot_lengths,
    )


@njit(cache=True)
def _eval_slot_excess_numba(
    x: float,
    tag: int,
    mean_d: float,
    cdf_flat: np.ndarray,
    kpmf_flat: np.ndarray,
    d_off: int,
    d_len: int,
    d_min: int,
    d_bin: int,
    g_mu: float,
    g_sig: float,
    g_g0: float,
    kx_flat: np.ndarray,
    kcdf_flat: np.ndarray,
    kint_flat: np.ndarray,
    k_off: int,
    k_len: int,
    use_round_adj: bool,
) -> float:
    """
    Evaluate ``E[(x - D)^+]`` for one packed distribution slot in ``O(1)`` (or ``O(log K)`` for knots).
    """
    if tag == _SLOT_NONE or x < 0.0:
        return 0.0

    if tag == _SLOT_DISCRETE:
        s_min = float(d_min)
        bs = float(d_bin)
        if x < s_min:
            return 0.0
        if x == s_min:
            if use_round_adj and d_len > 0:
                return 0.5 * bs * cdf_flat[d_off]
            return 0.0
        s_max = s_min + float(d_len - 1) * bs
        if x >= s_max:
            base_ex = x - mean_d
            if use_round_adj:
                base_ex += 0.5 * bs
            return base_ex if base_ex > 0.0 else 0.0
        idx = int(math.floor((x - s_min) / bs))
        if idx < 0:
            idx = 0
        elif idx >= d_len:
            idx = d_len - 1
        c_val = cdf_flat[d_off + idx]
        kp_val = kpmf_flat[d_off + idx]
        ex = x * c_val - kp_val
        if use_round_adj:
            ex += 0.5 * bs * c_val
        return ex if ex > 0.0 else 0.0

    if tag == _SLOT_GAUSSIAN:
        if g_sig <= 1e-12:
            m0 = g_mu if g_mu > 0.0 else 0.0
            return (x - m0) if x > m0 else 0.0
        gz = _std_norm_loss_g_numba((x - g_mu) / g_sig)
        diff = gz - g_g0
        return g_sig * diff if diff > 0.0 else 0.0

    # _SLOT_KNOTS:
    x_first = kx_flat[k_off]
    if x <= x_first:
        return 0.0
    x_last = kx_flat[k_off + k_len - 1]
    if x >= x_last:
        ex = kint_flat[k_off + k_len - 1] + (x - x_last)
        return ex if ex > 0.0 else 0.0
    lo = 0
    hi = k_len - 2
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if kx_flat[k_off + mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    x0 = kx_flat[k_off + lo]
    x1 = kx_flat[k_off + lo + 1]
    c0 = kcdf_flat[k_off + lo]
    c1 = kcdf_flat[k_off + lo + 1]
    dx = x - x0
    seg = x1 - x0
    slope = (c1 - c0) / seg if seg > 1e-15 else 0.0
    ex = kint_flat[k_off + lo] + dx * (c0 + 0.5 * slope * dx)
    return ex if ex > 0.0 else 0.0


@njit(cache=True)
def _eval_slot_cdf_numba(
    x: float,
    tag: int,
    cdf_flat: np.ndarray,
    d_off: int,
    d_len: int,
    d_min: int,
    d_bin: int,
    g_mu: float,
    g_sig: float,
    kx_flat: np.ndarray,
    kcdf_flat: np.ndarray,
    k_off: int,
    k_len: int,
) -> float:
    """Evaluate continuous/right-continuous ``F(x) = P(D <= x)`` for one packed distribution slot."""
    if tag == _SLOT_NONE or x < 0.0:
        return 0.0
    if tag == _SLOT_DISCRETE:
        s_min = float(d_min)
        if x < s_min:
            return 0.0
        bs = float(d_bin)
        idx = int(math.floor((x - s_min) / bs))
        if idx >= d_len - 1:
            return 1.0
        return cdf_flat[d_off + idx]
    if tag == _SLOT_GAUSSIAN:
        if g_sig <= 1e-12:
            m0 = g_mu if g_mu > 0.0 else 0.0
            return 1.0 if x >= m0 else 0.0
        return _std_norm_cdf_numba((x - g_mu) / g_sig)
    # _SLOT_KNOTS:
    x_first = kx_flat[k_off]
    if x < x_first:
        return 0.0
    x_last = kx_flat[k_off + k_len - 1]
    if x >= x_last:
        return 1.0
    lo = 0
    hi = k_len - 2
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if kx_flat[k_off + mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    x0 = kx_flat[k_off + lo]
    x1 = kx_flat[k_off + lo + 1]
    c0 = kcdf_flat[k_off + lo]
    c1 = kcdf_flat[k_off + lo + 1]
    seg = x1 - x0
    if seg <= 1e-15:
        return c1
    return c0 + (c1 - c0) * ((x - x0) / seg)


@njit(cache=True)
def _eval_item_cost_numba(
    i: int,
    x: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
    use_round_adj: bool,
) -> float:
    """
    Evaluate convex per-item newsvendor cost:
        f_i(x) = C_{u,i} * (E[D_i] - x) + (C_{u,i} + C_{o,i})_+ * E[(x - D_i)^+]
                 + C_{exp,i} * E[(x - D_i^{SL})^+]
    """
    ex_d = _eval_slot_excess_numba(
        x,
        int(p_tags[i]),
        p_means[i],
        p_cdf,
        p_kpmf,
        int(p_doff[i]),
        int(p_dlen[i]),
        int(p_dmin[i]),
        int(p_dbin[i]),
        p_gmu[i],
        p_gsig[i],
        p_gg0[i],
        p_kx,
        p_kcdf,
        p_kint,
        int(p_koff[i]),
        int(p_klen[i]),
        use_round_adj,
    )
    cost = cu_vec[i] * (p_means[i] - x) + cu_plus_co_vec[i] * ex_d
    if int(s_tags[i]) != _SLOT_NONE and cexp_vec[i] > 0.0:
        ex_sl = _eval_slot_excess_numba(
            x,
            int(s_tags[i]),
            s_means[i],
            s_cdf,
            s_kpmf,
            int(s_doff[i]),
            int(s_dlen[i]),
            int(s_dmin[i]),
            int(s_dbin[i]),
            s_gmu[i],
            s_gsig[i],
            s_gg0[i],
            s_kx,
            s_kcdf,
            s_kint,
            int(s_koff[i]),
            int(s_klen[i]),
            False,
        )
        cost += cexp_vec[i] * ex_sl
    return cost


@njit(cache=True)
def _eval_item_deriv_numba(
    i: int,
    x: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_cdf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_cdf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """Evaluate right-hand derivative ``f_i'(x)`` in continuous mode."""
    cdf_d = _eval_slot_cdf_numba(
        x,
        int(p_tags[i]),
        p_cdf,
        int(p_doff[i]),
        int(p_dlen[i]),
        int(p_dmin[i]),
        int(p_dbin[i]),
        p_gmu[i],
        p_gsig[i],
        p_kx,
        p_kcdf,
        int(p_koff[i]),
        int(p_klen[i]),
    )
    deriv = -cu_vec[i] + cu_plus_co_vec[i] * cdf_d
    if int(s_tags[i]) != _SLOT_NONE and cexp_vec[i] > 0.0:
        cdf_sl = _eval_slot_cdf_numba(
            x,
            int(s_tags[i]),
            s_cdf,
            int(s_doff[i]),
            int(s_dlen[i]),
            int(s_dmin[i]),
            int(s_dbin[i]),
            s_gmu[i],
            s_gsig[i],
            s_kx,
            s_kcdf,
            int(s_koff[i]),
            int(s_klen[i]),
        )
        deriv += cexp_vec[i] * cdf_sl
    return deriv


@njit(cache=True)
def _solve_single_item_penalized_numba(
    i: int,
    gamma: float,
    x_lb: float,
    x_ub: float,
    step: float,
    init_hi: float,
    search_cap: float,
    use_round_adj: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """
    Exact ``O(log M_i)`` minimizer of ``f_i(x_i) + gamma * x_i`` over ``x_i in [x_lb, x_ub]``
    (restricted to ``x_lb + m * step`` when ``step > 0``).
    """
    s_inf = -cu_vec[i] + cu_plus_co_vec[i] + (cexp_vec[i] if int(s_tags[i]) != _SLOT_NONE else 0.0)
    eff_ub = x_ub if not math.isinf(x_ub) else search_cap

    if step > 0.0:
        max_m = int(math.floor((eff_ub - x_lb) / step + 1e-9))
        if max_m <= 0:
            return x_lb
        if math.isinf(x_ub) and s_inf + gamma <= 1e-12:
            return x_lb + float(max_m) * step
        if use_round_adj and (cu_vec[i] - gamma) <= 0.0:
            return x_lb

        # Check slope at m = 0:
        f0 = _eval_item_cost_numba(
            i, x_lb, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        f1 = _eval_item_cost_numba(
            i, x_lb + step, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        slope0 = (f1 - f0) / step + gamma
        if (slope0 > 1e-14) if use_round_adj else (slope0 >= -1e-14):
            return x_lb

        hi_m = int(math.ceil((init_hi - x_lb) / step))
        if hi_m < 1:
            hi_m = 1
        if hi_m > max_m:
            hi_m = max_m

        while hi_m < max_m:
            xh = x_lb + float(hi_m) * step
            fh0 = _eval_item_cost_numba(
                i, xh, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            fh1 = _eval_item_cost_numba(
                i, xh + step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            sh = (fh1 - fh0) / step + gamma
            if (sh > 1e-14) if use_round_adj else (sh >= -1e-14):
                break
            hi_m = hi_m * 2
            if hi_m > max_m:
                hi_m = max_m

        lo_m = 0
        while lo_m < hi_m:
            mid = (lo_m + hi_m) >> 1
            xm = x_lb + float(mid) * step
            fm0 = _eval_item_cost_numba(
                i, xm, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            fm1 = _eval_item_cost_numba(
                i, xm + step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            sm = (fm1 - fm0) / step + gamma
            cond = (sm > 1e-14) if use_round_adj else (sm >= -1e-14)
            if cond:
                hi_m = mid
            else:
                lo_m = mid + 1
        return x_lb + float(lo_m) * step

    # Continuous mode (step == 0):
    if eff_ub <= x_lb:
        return x_lb
    if math.isinf(x_ub) and s_inf + gamma <= 1e-12:
        return eff_ub

    d_lo = _eval_item_deriv_numba(
        i, x_lb, cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
        s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
    ) + gamma
    if d_lo >= 0.0:
        return x_lb

    hi_x = init_hi if init_hi > x_lb + 1.0 else (x_lb + 1.0)
    if hi_x > eff_ub:
        hi_x = eff_ub
    while hi_x < eff_ub:
        d_hi = _eval_item_deriv_numba(
            i, hi_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        ) + gamma
        if d_hi >= 0.0:
            break
        hi_x = x_lb + 2.0 * (hi_x - x_lb)
        if hi_x > eff_ub:
            hi_x = eff_ub

    d_top = _eval_item_deriv_numba(
        i, hi_x, cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
        s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
    ) + gamma
    if d_top <= 0.0:
        return hi_x

    lo_x = x_lb
    for _ in range(54):
        mid_x = 0.5 * (lo_x + hi_x)
        dm = _eval_item_deriv_numba(
            i, mid_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        ) + gamma
        if dm >= 0.0:
            hi_x = mid_x
        else:
            lo_x = mid_x
    return 0.5 * (lo_x + hi_x)


@njit(cache=True)
def _solve_all_items_penalized_numba(
    gamma_vec: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    init_hi: np.ndarray,
    search_cap: np.ndarray,
    use_round_adj: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> np.ndarray:
    """Batch-solve all ``N`` separable Lagrangian item subproblems."""
    n = len(gamma_vec)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _solve_single_item_penalized_numba(
            i,
            gamma_vec[i],
            x_lb[i],
            x_ub[i],
            step_vec[i],
            init_hi[i],
            search_cap[i],
            use_round_adj,
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
        )
    return out


@njit(cache=True)
def _eval_total_cost_numba(
    x_vec: np.ndarray,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """Evaluate exact total newsvendor objective ``sum_{i=0}^{N-1} f_i(x_i)``."""
    tot = 0.0
    for i in range(len(x_vec)):
        tot += _eval_item_cost_numba(
            i,
            x_vec[i],
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
            False,
        )
    return tot


@njit(cache=True)
def _bisect_1d_constrained_numba(
    a_row: np.ndarray,
    b_cap: float,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    search_cap: np.ndarray,
    use_round_adj: bool,
    max_iters: int,
    tol: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fast 1D Numba shadow-price bisection for ``a_row @ x <= b_cap`` with ``a_row >= 0``."""
    n = len(a_row)
    lam_ub = 0.0
    for i in range(n):
        ai = a_row[i]
        if ai > 1e-15:
            if step_vec[i] > 0.0:
                f0 = _eval_item_cost_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                f1 = _eval_item_cost_numba(
                    i, x_lb[i] + step_vec[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                s0 = (f1 - f0) / step_vec[i]
            else:
                s0 = _eval_item_deriv_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                    s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
                )
            if -s0 > 0.0:
                cand = (-s0) / ai
                if cand > lam_ub:
                    lam_ub = cand
            if cu_vec[i] > 0.0:
                cand2 = cu_vec[i] / ai
                if cand2 > lam_ub:
                    lam_ub = cand2

    lam_ub = lam_ub * (1.0 + 1e-7) + 1e-9
    lam_lb = 0.0
    gamma_vec = np.empty(n, dtype=np.float64)

    for _ in range(max_iters):
        lam_mid = 0.5 * (lam_lb + lam_ub)
        for i in range(n):
            gamma_vec[i] = lam_mid * a_row[i]
        x_mid = _solve_all_items_penalized_numba(
            gamma_vec, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj,
            cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
        )
        used = 0.0
        for i in range(n):
            used += a_row[i] * x_mid[i]
        if used <= b_cap:
            lam_ub = lam_mid
        else:
            lam_lb = lam_mid
        if (lam_ub - lam_lb) <= tol * (1.0 if lam_ub < 1.0 else lam_ub):
            break

    for i in range(n):
        gamma_vec[i] = lam_ub * a_row[i]
    x_final = _solve_all_items_penalized_numba(
        gamma_vec, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj,
        cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    )
    return x_final, lam_ub


@njit(cache=True)
def _primal_polish_lattice_numba(
    x_in: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lam: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    feas_tol_vec: np.ndarray,
    do_fill_in: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> np.ndarray:
    """
    Compiled Numba discrete primal repair & greedy slack fill-in on the lattice ``x_lb + m * step``:
    1. If ``A @ x > b`` (due to discrete jump ties at the optimal dual ``lambda``), greedily steps
       down items ``x_i -> x_i - step_i`` with minimum cost increase per unit of violation removed.
    2. Once ``A @ x <= b`` and ``do_fill_in=True``, greedily steps up items ``x_i -> x_i + step_i``
       that strictly reduce expected cost ``f_i`` without violating any constraint ``A @ x <= b``.
    """
    m_con, n = A.shape
    x = x_in.copy()
    lhs = np.zeros(m_con, dtype=np.float64)
    for m in range(m_con):
        s_val = 0.0
        for i in range(n):
            s_val += A[m, i] * x[i]
        lhs[m] = s_val

    cur_f = np.empty(n, dtype=np.float64)
    for i in range(n):
        cur_f[i] = _eval_item_cost_numba(
            i, x[i], cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            False,
        )

    # Phase 1: Feasibility repair (step down / up toward feasibility):
    max_repair_steps = max(2000, 20 * n)
    for _ in range(max_repair_steps):
        any_viol = False
        for m in range(m_con):
            if lhs[m] - b[m] > feas_tol_vec[m]:
                any_viol = True
                break
        if not any_viol:
            break

        best_i = -1
        best_dir = 0.0
        best_ratio = np.inf

        for i in range(n):
            st = step_vec[i]
            if st <= 0.0:
                continue
            # Candidate step down (-st):
            if x[i] - st >= x_lb[i] - 1e-12:
                red = 0.0
                worsens = False
                for m in range(m_con):
                    viol = lhs[m] - b[m]
                    delta_lhs = -A[m, i] * st
                    if viol > feas_tol_vec[m]:
                        if delta_lhs < 0.0:
                            gain = -delta_lhs if -delta_lhs < viol else viol
                            red += gain
                        elif delta_lhs > 1e-15:
                            worsens = True
                            break
                    else:
                        if lhs[m] + delta_lhs - b[m] > feas_tol_vec[m]:
                            worsens = True
                            break
                if not worsens and red > 1e-15:
                    f_dn = _eval_item_cost_numba(
                        i, x[i] - st, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        False,
                    )
                    df_cost = f_dn - cur_f[i]
                    ratio = (df_cost if df_cost > 0.0 else 0.0) / red
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_i = i
                        best_dir = -st

        if best_i < 0:
            break
        x[best_i] += best_dir
        for m in range(m_con):
            lhs[m] += A[m, best_i] * best_dir
        cur_f[best_i] = _eval_item_cost_numba(
            best_i, x[best_i], cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            False,
        )

    if not do_fill_in:
        return x

    # Check feasibility before fill-in:
    for m in range(m_con):
        if lhs[m] - b[m] > feas_tol_vec[m]:
            return x

    # Phase 2: Greedy marginal slack fill-in (cache next-step costs once, update O(M) per step):
    next_f = np.empty(n, dtype=np.float64)
    can_up = np.zeros(n, dtype=np.int8)
    res_weight = np.empty(n, dtype=np.float64)
    for i in range(n):
        st = step_vec[i]
        rw = 0.0
        for m in range(m_con):
            if A[m, i] > 0.0:
                w = lam[m] if lam[m] > 1e-6 else 1.0
                rw += w * A[m, i] * st
        res_weight[i] = rw if rw > 1e-12 else 1.0
        if st > 0.0 and x[i] + st <= x_ub[i] + 1e-12:
            nf = _eval_item_cost_numba(
                i, x[i] + st, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                False,
            )
            next_f[i] = nf
            if nf < cur_f[i] - 1e-12:
                can_up[i] = 1

    max_fill_steps = max(2000, 20 * n)
    for _ in range(max_fill_steps):
        best_i = -1
        best_score = 0.0
        for i in range(n):
            if can_up[i] == 0:
                continue
            st = step_vec[i]
            fits = True
            for m in range(m_con):
                if lhs[m] + A[m, i] * st - b[m] > feas_tol_vec[m]:
                    fits = False
                    break
            if not fits:
                can_up[i] = 0
                continue
            gain = cur_f[i] - next_f[i]
            score = gain / res_weight[i]
            if score > best_score:
                best_score = score
                best_i = i

        if best_i < 0:
            break

        st_b = step_vec[best_i]
        x[best_i] += st_b
        cur_f[best_i] = next_f[best_i]
        for m in range(m_con):
            lhs[m] += A[m, best_i] * st_b

        if x[best_i] + st_b <= x_ub[best_i] + 1e-12:
            nf = _eval_item_cost_numba(
                best_i, x[best_i] + st_b, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                False,
            )
            next_f[best_i] = nf
            can_up[best_i] = 1 if (nf < cur_f[best_i] - 1e-12) else 0
        else:
            can_up[best_i] = 0

    return x


@njit(cache=True)
def _eval_lagrangian_dual_bound_numba(
    A: np.ndarray,
    b: np.ndarray,
    lam: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    init_hi: np.ndarray,
    search_cap: np.ndarray,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """
    Evaluate the exact unregularized Lagrangian dual lower bound (Perakis et al., 2020, Remark 1):
        D(lambda) = -lambda^T b + sum_{i=1}^N min_{x_i in X_i} [f_i(x_i) + (A^T lambda)_i * x_i]
    Guaranteed by weak duality to satisfy ``D(lambda) <= F(x)`` for every feasible ``x in X``
    with ``A @ x <= b`` whenever ``lambda >= 0``.
    """
    m_con, n = A.shape
    gamma = np.zeros(n, dtype=np.float64)
    lam_dot_b = 0.0
    for m in range(m_con):
        lm = lam[m] if lam[m] > 0.0 else 0.0
        if lm > 0.0:
            lam_dot_b += lm * b[m]
            for i in range(n):
                gamma[i] += lm * A[m, i]

    x_star = _solve_all_items_penalized_numba(
        gamma,
        x_lb,
        x_ub,
        step_vec,
        init_hi,
        search_cap,
        False,
        cu_vec,
        cu_plus_co_vec,
        cexp_vec,
        p_tags,
        p_means,
        p_cdf,
        p_kpmf,
        p_doff,
        p_dlen,
        p_dmin,
        p_dbin,
        p_gmu,
        p_gsig,
        p_gg0,
        p_kx,
        p_kcdf,
        p_kint,
        p_koff,
        p_klen,
        s_tags,
        s_means,
        s_cdf,
        s_kpmf,
        s_doff,
        s_dlen,
        s_dmin,
        s_dbin,
        s_gmu,
        s_gsig,
        s_gg0,
        s_kx,
        s_kcdf,
        s_kint,
        s_koff,
        s_klen,
    )
    dual_val = -lam_dot_b
    for i in range(n):
        fi = _eval_item_cost_numba(
            i,
            x_star[i],
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
            False,
        )
        dual_val += fi + gamma[i] * x_star[i]
    return dual_val


@njit(cache=True)
def _solve_single_item_oda_smooth_numba(
    i: int,
    gamma: float,
    eta: float,
    x_lb: float,
    top_x: float,
    step: float,
    max_m: int,
    s0: float,
    use_round_adj: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """
    Exact ``O(log M_i)`` Moreau-Yosida smooth primal response ``tilde_x_i(gamma; eta)`` for ODA
    coordinate binary search on both discrete/case-pack CDFs (``step > 0``) and continuous CDFs (``step == 0``).

    In discrete/case-pack mode, adds proximal curvature ``(eta / 2) * delta_{i,m}^2`` to each incremental
    step ``delta_{i,m} in [0, 1]``, making ``delta_{i,m}^*(gamma) = clip((-gamma - s_{i,m}) / eta, 0, 1)``
    continuous and strictly decreasing on active ramps while collapsing the ramp sum via an exact ``O(1)``
    telescoping difference ``f_i(x_lb + m_zero * step) - f_i(x_lb + m_full * step)``.
    """
    if step > 0.0:
        if max_m <= 0:
            return x_lb
        neg_g = -gamma
        if neg_g <= s0:
            return x_lb

        thresh_full = neg_g - eta
        if thresh_full <= s0:
            m_full = 0
        else:
            lo = 0
            hi = max_m
            while lo < hi:
                mid = (lo + hi) >> 1
                xm = x_lb + float(mid) * step
                fm0 = _eval_item_cost_numba(
                    i, xm, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                fm1 = _eval_item_cost_numba(
                    i, xm + step, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                sm = (fm1 - fm0) / step
                if sm >= thresh_full:
                    hi = mid
                else:
                    lo = mid + 1
            m_full = lo

        if m_full >= max_m:
            return x_lb + float(max_m) * step

        xf0 = x_lb + float(m_full) * step
        f_mfull = _eval_item_cost_numba(
            i, xf0, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        f_mfull_next = _eval_item_cost_numba(
            i, xf0 + step, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        s_mfull = (f_mfull_next - f_mfull) / step
        if s_mfull >= neg_g:
            return xf0

        if m_full + 1 >= max_m:
            m_zero = max_m
            f_mzero = f_mfull_next
        else:
            f_mfull_next2 = _eval_item_cost_numba(
                i, xf0 + 2.0 * step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            if (f_mfull_next2 - f_mfull_next) / step >= neg_g:
                m_zero = m_full + 1
                f_mzero = f_mfull_next
            else:
                lo2 = m_full + 2
                hi2 = max_m
                while lo2 < hi2:
                    mid2 = (lo2 + hi2) >> 1
                    xm2 = x_lb + float(mid2) * step
                    fa = _eval_item_cost_numba(
                        i, xm2, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    fb = _eval_item_cost_numba(
                        i, xm2 + step, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    if (fb - fa) / step >= neg_g:
                        hi2 = mid2
                    else:
                        lo2 = mid2 + 1
                m_zero = lo2
                f_mzero = _eval_item_cost_numba(
                    i, x_lb + float(m_zero) * step, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )

        cnt = float(m_zero - m_full)
        sum_slopes = (f_mzero - f_mfull) / step
        frac = (cnt * neg_g - sum_slopes) / eta
        if frac < 0.0:
            frac = 0.0
        elif frac > cnt:
            frac = cnt
        return x_lb + (float(m_full) + frac) * step

    if top_x <= x_lb + 1e-14:
        return x_lb
    if s0 + gamma >= 0.0:
        return x_lb
    span = top_x - x_lb
    inv_span = 1.0 / (span if span > 1.0 else 1.0)
    d_hi = (
        _eval_item_deriv_numba(
            i, top_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        )
        + eta * (top_x - x_lb) * inv_span
        + gamma
    )
    if d_hi <= 0.0:
        return top_x

    lo_x = x_lb
    hi_x = top_x
    for _ in range(52):
        mid_x = 0.5 * (lo_x + hi_x)
        dm = (
            _eval_item_deriv_numba(
                i, mid_x, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
            )
            + eta * (mid_x - x_lb) * inv_span
            + gamma
        )
        if dm >= 0.0:
            hi_x = mid_x
        else:
            lo_x = mid_x
    return 0.5 * (lo_x + hi_x)


@njit(cache=True, inline="always")
def _solve_oda_table_item_numba(
    gamma: float,
    eta: float,
    x_lb: float,
    step: float,
    max_m: int,
    s_off: int,
    f_off: int,
    s_flat: np.ndarray,
    csum_s_flat: np.ndarray,
) -> float:
    """
    Fast ``O(log M_i)`` L1/L2-cached table lookup for ``tilde_x_i(gamma; eta)`` over precomputed
    economically weighted mixture marginal slopes ``s_flat[s_off : s_off + max_m]`` and cumulative
    slopes ``csum_s_flat[f_off : f_off + max_m + 1]``.
    """
    if max_m <= 0:
        return x_lb
    neg_g = -gamma
    s0 = s_flat[s_off]
    if neg_g <= s0:
        return x_lb

    thresh_full = neg_g - eta
    s_last = s_flat[s_off + max_m - 1]
    if thresh_full <= s0:
        m_full = 0
    elif s_last < thresh_full:
        return x_lb + float(max_m) * step
    else:
        lo = 0
        hi = max_m
        while lo < hi:
            mid = (lo + hi) >> 1
            if s_flat[s_off + mid] >= thresh_full:
                hi = mid
            else:
                lo = mid + 1
        m_full = lo

    if m_full >= max_m:
        return x_lb + float(max_m) * step

    s_mfull = s_flat[s_off + m_full]
    if s_mfull >= neg_g:
        return x_lb + float(m_full) * step

    if m_full + 1 >= max_m:
        m_zero = max_m
    elif s_flat[s_off + m_full + 1] >= neg_g:
        m_zero = m_full + 1
    elif s_last < neg_g:
        m_zero = max_m
    else:
        lo2 = m_full + 2
        hi2 = max_m
        while lo2 < hi2:
            mid2 = (lo2 + hi2) >> 1
            if s_flat[s_off + mid2] >= neg_g:
                hi2 = mid2
            else:
                lo2 = mid2 + 1
        m_zero = lo2

    cnt = float(m_zero - m_full)
    sum_slopes = csum_s_flat[f_off + m_zero] - csum_s_flat[f_off + m_full]
    frac = (cnt * neg_g - sum_slopes) / eta
    if frac < 0.0:
        frac = 0.0
    elif frac > cnt:
        frac = cnt
    return x_lb + (float(m_full) + frac) * step


@njit(cache=True)
def _solve_oda_constrained_numba(
    A: np.ndarray,
    b: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    feas_tol_vec: np.ndarray,
    is_lattice: bool,
    all_primary_discrete: bool,
    use_round_adj: bool,
    max_iters: int,
    tol: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generalized Optimal Distribution Algorithm (Perakis, Singhvi & Spantidakis, 2020) via pure
    compiled Numba 1D coordinate dual binary searches over ``A @ x <= b`` (``A >= 0``), extended
    to discrete count CDFs, case-pack lattices, and perishable shelf-life mixtures via upfront
    precomputation of the economically weighted mixture marginal-slope & cumulative-slope tables.
    """
    m_con, n = A.shape
    top_vec = np.empty(n, dtype=np.float64)
    max_m_vec = np.zeros(n, dtype=np.int64)
    oda_step = np.zeros(n, dtype=np.float64)
    table_m = np.zeros(n, dtype=np.int64)
    s0_vec = np.zeros(n, dtype=np.float64)

    tot_table_steps = 0
    for i in range(n):
        tx = x_unc[i] if x_unc[i] > x_lb[i] else x_lb[i]
        if tx > x_ub[i]:
            tx = x_ub[i]
        top_vec[i] = tx
        st = step_vec[i]
        if st > 0.0:
            mm = int(math.floor((tx - x_lb[i]) / st + 1e-9))
            mm = mm if mm > 0 else 0
            max_m_vec[i] = mm
            oda_step[i] = st
            table_m[i] = mm
            tot_table_steps += mm
        else:
            span_i = tx - x_lb[i]
            if span_i > 1e-14:
                is_pwl_disc = (int(p_tags[i]) == _SLOT_DISCRETE) and (
                    (int(s_tags[i]) == _SLOT_NONE)
                    or (int(s_tags[i]) == _SLOT_DISCRETE and int(s_dbin[i]) == int(p_dbin[i]))
                )
                if is_pwl_disc:
                    dk = float(p_dbin[i])
                    lb_al = abs(x_lb[i] - math.floor(x_lb[i] / dk + 0.5) * dk) <= 1e-9
                    tx_al = abs(tx - math.floor(tx / dk + 0.5) * dk) <= 1e-9
                    if lb_al and tx_al:
                        mm_c = int(math.floor(span_i / dk + 0.5))
                        if mm_c > 0:
                            oda_step[i] = dk
                            table_m[i] = mm_c
                            tot_table_steps += mm_c
                            continue
                if (
                    int(p_tags[i]) == _SLOT_DISCRETE
                    and abs(x_lb[i] - math.floor(x_lb[i] + 0.5)) <= 1e-9
                    and abs(tx - math.floor(tx + 0.5)) <= 1e-9
                    and span_i <= 256.0
                ):
                    mm_c = 4 * int(math.floor(span_i + 0.5))
                    if mm_c < 32:
                        mm_c = 32
                else:
                    mm_c = 256
                oda_step[i] = span_i / float(mm_c)
                table_m[i] = mm_c
                tot_table_steps += mm_c

    # Precompute economically weighted mixture marginal slopes s_{i,m} = -C_{u,i} + (a_i + b_i) H_{i,m}
    # and cumulative slope sums once upfront whenever total segments fit comfortably in cache (<= 4M):
    use_table = tot_table_steps <= 4_000_000
    s_off = np.zeros(n, dtype=np.int64)
    f_off = np.zeros(n, dtype=np.int64)
    if use_table:
        s_flat = np.empty(tot_table_steps, dtype=np.float64)
        csum_s_flat = np.empty(tot_table_steps + n, dtype=np.float64)
    else:
        s_flat = np.empty(0, dtype=np.float64)
        csum_s_flat = np.empty(0, dtype=np.float64)

    s_cur = 0
    f_cur = 0
    slope_acc = 0.0
    slope_cnt = 0
    for i in range(n):
        if use_table:
            mm = table_m[i]
            s_off[i] = s_cur
            f_off[i] = f_cur
            csum_s_flat[f_cur] = 0.0
            if mm > 0:
                st_i = oda_step[i]
                lb_i = x_lb[i]
                prev_f = _eval_item_cost_numba(
                    i, lb_i, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                prev_s = -1e300
                acc_s = 0.0
                for m_step in range(mm):
                    nxt_f = _eval_item_cost_numba(
                        i, lb_i + float(m_step + 1) * st_i, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    sm = (nxt_f - prev_f) / st_i
                    if sm < prev_s:
                        sm = prev_s
                    prev_s = sm
                    prev_f = nxt_f
                    s_flat[s_cur + m_step] = sm
                    acc_s += sm
                    csum_s_flat[f_cur + m_step + 1] = acc_s
                s0 = s_flat[s_cur]
                s0_vec[i] = s0
                if s0 < 0.0:
                    slope_acc += -s0
                    slope_cnt += 1
            s_cur += mm
            f_cur += mm + 1
        else:
            st = step_vec[i]
            if st > 0.0:
                if max_m_vec[i] > 0:
                    f0 = _eval_item_cost_numba(
                        i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    f1 = _eval_item_cost_numba(
                        i, x_lb[i] + st, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    s0 = (f1 - f0) / st
                    s0_vec[i] = s0
                    if s0 < 0.0:
                        slope_acc += -s0
                        slope_cnt += 1
            elif top_vec[i] > x_lb[i] + 1e-14:
                s0 = _eval_item_deriv_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                    s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
                )
                s0_vec[i] = s0
                if s0 < 0.0:
                    slope_acc += -s0
                    slope_cnt += 1

    slope_scale = (slope_acc / float(slope_cnt)) if slope_cnt > 0 else 1.0
    if slope_scale < 1e-3:
        slope_scale = 1e-3

    nnz = 0
    for m in range(m_con):
        for i in range(n):
            if A[m, i] > 1e-15:
                nnz += 1
    a_indptr = np.zeros(m_con + 1, dtype=np.int64)
    a_indices = np.empty(nnz, dtype=np.int64)
    a_data = np.empty(nnz, dtype=np.float64)
    cursor = 0
    for m in range(m_con):
        a_indptr[m] = cursor
        for i in range(n):
            val = A[m, i]
            if val > 1e-15:
                a_indices[cursor] = i
                a_data[cursor] = val
                cursor += 1
    a_indptr[m_con] = cursor

    lam = np.zeros(m_con, dtype=np.float64)
    gamma = np.zeros(n, dtype=np.float64)

    if use_table or is_lattice or all_primary_discrete:
        eta_schedule = np.array(
            [1e-2 * slope_scale, 3e-4 * slope_scale, 1e-6 * slope_scale], dtype=np.float64
        )
    else:
        eta_schedule = np.array([1e-5 * slope_scale, 1e-9 * slope_scale], dtype=np.float64)

    sweeps_per_stage = max(80, int(max_iters))
    prev_dlam = np.zeros(m_con, dtype=np.float64)
    cur_dlam = np.zeros(m_con, dtype=np.float64)
    lam_before = np.empty(m_con, dtype=np.float64)

    for s_idx in range(len(eta_schedule)):
        eta = eta_schedule[s_idx]
        stage_tol = tol * (10.0 if s_idx == 0 else (2.0 if s_idx + 1 < len(eta_schedule) else 0.25))
        max_bisect = 26 if s_idx == 0 else (36 if s_idx + 1 < len(eta_schedule) else 50)
        for p_zero_i in range(m_con):
            prev_dlam[p_zero_i] = 0.0
        for sw_idx in range(sweeps_per_stage):
            for m in range(m_con):
                lam_before[m] = lam[m]
            max_rel_lam_diff = 0.0
            max_lam_val = 1.0
            for m in range(m_con):
                start_p = a_indptr[m]
                end_p = a_indptr[m + 1]
                old_lm = lam[m]
                if start_p == end_p:
                    lam[m] = 0.0
                    continue

                if old_lm > 0.0:
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        g_new = gamma[idx_i] - old_lm * a_data[p]
                        gamma[idx_i] = g_new if g_new > 0.0 else 0.0

                lhs_zero = 0.0
                lam_ub = 0.0
                for p in range(start_p, end_p):
                    idx_i = a_indices[p]
                    a_mi = a_data[p]
                    if use_table:
                        xi0 = _solve_oda_table_item_numba(
                            gamma[idx_i], eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                            s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                        )
                    else:
                        xi0 = _solve_single_item_oda_smooth_numba(
                            idx_i, gamma[idx_i], eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                            max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                            cu_vec, cu_plus_co_vec, cexp_vec,
                            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        )
                    lhs_zero += a_mi * xi0
                    rem = -s0_vec[idx_i] - gamma[idx_i]
                    if rem > 0.0:
                        cand = rem / a_mi
                        if cand > lam_ub:
                            lam_ub = cand

                cap_m = b[m]
                denom_cap = abs(cap_m) if abs(cap_m) > 1.0 else 1.0
                row_btol = feas_tol_vec[m] * 0.25
                stage_btol = 0.05 * stage_tol * denom_cap
                if stage_btol > row_btol:
                    row_btol = stage_btol
                if lhs_zero <= cap_m + row_btol:
                    new_lm = 0.0
                else:
                    lo = 0.0
                    hi = lam_ub * (1.0 + 1e-8) + 1e-11
                    for _ in range(max_bisect):
                        mid = 0.5 * (lo + hi)
                        lhs_mid = 0.0
                        if use_table:
                            for p in range(start_p, end_p):
                                idx_i = a_indices[p]
                                a_mi = a_data[p]
                                lhs_mid += a_mi * _solve_oda_table_item_numba(
                                    gamma[idx_i] + mid * a_mi, eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                                    s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                                )
                        else:
                            for p in range(start_p, end_p):
                                idx_i = a_indices[p]
                                a_mi = a_data[p]
                                lhs_mid += a_mi * _solve_single_item_oda_smooth_numba(
                                    idx_i, gamma[idx_i] + mid * a_mi, eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                                    max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                                    cu_vec, cu_plus_co_vec, cexp_vec,
                                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                                )
                        if lhs_mid > cap_m:
                            lo = mid
                        else:
                            hi = mid
                        if abs(lhs_mid - cap_m) <= row_btol or (hi - lo) <= 1e-12 * (1.0 if hi < 1.0 else hi):
                            break
                    new_lm = hi
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        gamma[idx_i] += new_lm * a_data[p]

                lam[m] = new_lm
                if new_lm > max_lam_val:
                    max_lam_val = new_lm
                diff_lm = abs(new_lm - old_lm)
                if diff_lm > max_rel_lam_diff:
                    max_rel_lam_diff = diff_lm

            if max_rel_lam_diff <= stage_tol * max_lam_val:
                kkt_ok = True
                for m in range(m_con):
                    start_p = a_indptr[m]
                    end_p = a_indptr[m + 1]
                    lhs_m = 0.0
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        if use_table:
                            xim = _solve_oda_table_item_numba(
                                gamma[idx_i], eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                                s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                            )
                        else:
                            xim = _solve_single_item_oda_smooth_numba(
                                idx_i, gamma[idx_i], eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                                max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                                cu_vec, cu_plus_co_vec, cexp_vec,
                                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                            )
                        lhs_m += a_data[p] * xim
                    denom_b = abs(b[m]) if abs(b[m]) > 1.0 else 1.0
                    err_m = abs(lhs_m - b[m]) if lam[m] > 0.0 else (lhs_m - b[m] if lhs_m > b[m] else 0.0)
                    if err_m > stage_tol * denom_b + feas_tol_vec[m]:
                        kkt_ok = False
                        break
                if kkt_ok:
                    break

            # Safe geometric ridge extrapolation when consecutive Gauss-Seidel dual displacements
            # align strongly (e.g. collinear store budget + department sub-budget constraints):
            dot_cc = 0.0
            dot_pp = 0.0
            dot_cp = 0.0
            for m in range(m_con):
                dl = lam[m] - lam_before[m]
                cur_dlam[m] = dl
                dot_cc += dl * dl
                dot_pp += prev_dlam[m] * prev_dlam[m]
                dot_cp += dl * prev_dlam[m]
            if sw_idx >= 2 and (sw_idx % 3 == 2) and dot_cc > 1e-24 and dot_pp > 1e-24 and dot_cp > 0.0:
                cos_sim = dot_cp / math.sqrt(dot_cc * dot_pp)
                if cos_sim > 0.90:
                    ratio = math.sqrt(dot_cc / dot_pp)
                    if ratio > 0.92:
                        ratio = 0.92
                    extrap = ratio / (1.0 - ratio)
                    if extrap > 6.0:
                        extrap = 6.0
                    for m in range(m_con):
                        nl = lam[m] + extrap * cur_dlam[m]
                        lam[m] = nl if nl > 0.0 else 0.0
                    for i in range(n):
                        gamma[i] = 0.0
                    for m in range(m_con):
                        lm_val = lam[m]
                        if lm_val > 0.0:
                            for p in range(a_indptr[m], a_indptr[m + 1]):
                                gamma[a_indices[p]] += lm_val * a_data[p]
                    for m in range(m_con):
                        prev_dlam[m] = 0.0
                    continue
            for m in range(m_con):
                prev_dlam[m] = cur_dlam[m]

    eta_final = eta_schedule[len(eta_schedule) - 1]
    x_smooth = np.empty(n, dtype=np.float64)
    for i in range(n):
        if use_table:
            x_smooth[i] = _solve_oda_table_item_numba(
                gamma[i], eta_final, x_lb[i], oda_step[i], table_m[i],
                s_off[i], f_off[i], s_flat, csum_s_flat,
            )
        else:
            x_smooth[i] = _solve_single_item_oda_smooth_numba(
                i, gamma[i], eta_final, x_lb[i], top_vec[i], step_vec[i],
                max_m_vec[i], s0_vec[i], use_round_adj,
                cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            )
    return x_smooth, lam


def _build_incremental_pwl_model(
    A: np.ndarray,
    b: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    q9995_top: np.ndarray,
    has_neg_A: np.ndarray,
    is_lattice: bool,
    max_breakpoints: int,
    eval_item_cost_fn: Any,
    asymptotic_slopes: np.ndarray,
    disc_kink_steps: np.ndarray | None = None,
    zoom_centers: np.ndarray | None = None,
    zoom_radius_steps: int = 12,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    sparse.csc_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
]:
    """
    Construct the sparse incremental-delta convex piecewise-linear LP/MILP formulation:
        x_i = x_lb[i] + scale_i * sum_{k} delta_{i,k}
    where ``0 <= delta_{i,k} <= ub_{i,k}`` (with ``scale_i = step_vec[i]`` and ``integrality = 1``
    in lattice mode, or ``scale_i = 1.0`` and ``integrality = 0`` in continuous mode).

    Because ``f_i`` is convex, segment slopes ``c_{i,0} <= c_{i,1} <= ...`` are monotonically
    non-decreasing, requiring **zero SOS2 or binary variables**!
    """
    m_con, n = A.shape
    b_rhs = b - A @ x_lb

    c_list: list[float] = []
    ub_list: list[float] = []
    var_item_idx: list[int] = []
    var_scales: list[float] = []
    any_coarse_lattice = False

    for i in range(n):
        lb_i = float(x_lb[i])
        ub_i = float(x_ub[i])
        if has_neg_A[i]:
            if math.isfinite(ub_i):
                top_i = ub_i
            else:
                base_top = max(float(x_unc[i]), float(q9995_top[i]), lb_i + (20.0 * step_vec[i] if is_lattice else 20.0))
                top_i = base_top
        else:
            top_i = min(ub_i, max(lb_i, float(x_unc[i])))

        if is_lattice:
            st = float(step_vec[i])
            total_steps = max(0, int(round((top_i - lb_i) / st)))
            if total_steps > 0:
                if zoom_centers is not None:
                    c_m = int(round((float(zoom_centers[i]) - lb_i) / st))
                    c_m = max(0, min(total_steps, c_m))
                    lo_z = max(0, c_m - zoom_radius_steps)
                    hi_z = min(total_steps, c_m + zoom_radius_steps)
                    fine = np.arange(lo_z, hi_z + 1, dtype=np.int64)
                    left_coarse = (
                        np.unique(np.rint(np.linspace(0, lo_z, min(lo_z + 1, 10))).astype(np.int64))
                        if lo_z > 0
                        else np.empty(0, dtype=np.int64)
                    )
                    right_coarse = (
                        np.unique(
                            np.rint(np.linspace(hi_z, total_steps, min(total_steps - hi_z + 1, 10))).astype(np.int64)
                        )
                        if hi_z < total_steps
                        else np.empty(0, dtype=np.int64)
                    )
                    m_knots = np.unique(np.concatenate([left_coarse, fine, right_coarse]))
                elif total_steps <= max_breakpoints:
                    m_knots = np.arange(0, total_steps + 1, dtype=np.int64)
                else:
                    any_coarse_lattice = True
                    # Concentrate half the knots near x_unc[i] and spread the rest across [0, total_steps]:
                    unc_m = max(0, min(total_steps, int(round((float(x_unc[i]) - lb_i) / st))))
                    n_global = max(4, max_breakpoints // 2)
                    g_knots = np.rint(np.linspace(0, total_steps, n_global + 1)).astype(np.int64)
                    rad = max(4, max_breakpoints // 4)
                    l_lo = max(0, unc_m - rad)
                    l_hi = min(total_steps, unc_m + rad)
                    l_knots = np.arange(l_lo, l_hi + 1, max(1, (l_hi - l_lo) // max(1, max_breakpoints // 2)), dtype=np.int64)
                    m_knots = np.unique(np.concatenate([g_knots, l_knots, np.array([0, unc_m, total_steps], dtype=np.int64)]))

                f_vals = np.array([eval_item_cost_fn(i, lb_i + float(m) * st) for m in m_knots], dtype=np.float64)
                prev_slope = -np.inf
                for k in range(len(m_knots) - 1):
                    dm = int(m_knots[k + 1] - m_knots[k])
                    if dm <= 0:
                        continue
                    slope_pack = (f_vals[k + 1] - f_vals[k]) / float(dm)
                    if slope_pack < prev_slope:
                        slope_pack = prev_slope
                    prev_slope = slope_pack
                    c_list.append(float(slope_pack))
                    ub_list.append(float(dm))
                    var_item_idx.append(i)
                    var_scales.append(st)

            if has_neg_A[i] and math.isinf(ub_i):
                ray_slope = max(
                    c_list[-1] if (var_item_idx and var_item_idx[-1] == i) else -np.inf,
                    float(asymptotic_slopes[i]) * st,
                )
                c_list.append(float(ray_slope))
                ub_list.append(np.inf)
                var_item_idx.append(i)
                var_scales.append(st)
        else:
            span = top_i - lb_i
            if span > 1e-12:
                dk_i = float(disc_kink_steps[i]) if disc_kink_steps is not None else 0.0
                if dk_i > 0.0:
                    # Discrete PMF has exact piecewise-linear kinks exclusively at multiples of dk_i:
                    k_lo = int(math.ceil((lb_i + 1e-12) / dk_i))
                    k_hi = int(math.floor((top_i - 1e-12) / dk_i))
                    n_kinks = max(0, k_hi - k_lo + 1)
                    if n_kinks <= max(max_breakpoints, 128):
                        mid_kinks = (
                            (np.arange(k_lo, k_hi + 1, dtype=np.float64) * dk_i)
                            if n_kinks > 0
                            else np.empty(0, dtype=np.float64)
                        )
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), mid_kinks, np.array([top_i], dtype=np.float64)])
                        )
                    elif zoom_centers is not None:
                        zc_k = int(round(max(lb_i, min(top_i, float(zoom_centers[i]))) / dk_i))
                        zlo_k = max(k_lo, zc_k - zoom_radius_steps)
                        zhi_k = min(k_hi, zc_k + zoom_radius_steps)
                        fine_k = np.arange(zlo_k, zhi_k + 1, dtype=np.int64)
                        left_k = (
                            np.rint(np.linspace(k_lo, zlo_k, min(zlo_k - k_lo + 1, 10))).astype(np.int64)
                            if zlo_k > k_lo
                            else np.empty(0, dtype=np.int64)
                        )
                        right_k = (
                            np.rint(np.linspace(zhi_k, k_hi, min(k_hi - zhi_k + 1, 10))).astype(np.int64)
                            if zhi_k < k_hi
                            else np.empty(0, dtype=np.int64)
                        )
                        all_k = np.unique(np.concatenate([left_k, fine_k, right_k])).astype(np.float64) * dk_i
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), all_k, np.array([top_i], dtype=np.float64)])
                        )
                    else:
                        any_coarse_lattice = True
                        sub_k = np.unique(np.rint(np.linspace(k_lo, k_hi, max_breakpoints)).astype(np.int64)).astype(np.float64) * dk_i
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), sub_k, np.array([top_i], dtype=np.float64)])
                        )
                elif zoom_centers is not None:
                    zc = max(lb_i, min(top_i, float(zoom_centers[i])))
                    rad_x = max(1e-3, 0.08 * span)
                    zlo = max(lb_i, zc - rad_x)
                    zhi = min(top_i, zc + rad_x)
                    t_knots = np.unique(
                        np.concatenate(
                            [
                                np.linspace(lb_i, zlo, 8),
                                np.linspace(zlo, zhi, max_breakpoints),
                                np.linspace(zhi, top_i, 8),
                            ]
                        )
                    )
                else:
                    t_knots = np.linspace(lb_i, top_i, max_breakpoints + 1)

                f_vals = np.array([eval_item_cost_fn(i, float(t)) for t in t_knots], dtype=np.float64)
                prev_slope = -np.inf
                for k in range(len(t_knots) - 1):
                    dt = float(t_knots[k + 1] - t_knots[k])
                    if dt <= 1e-14:
                        continue
                    slope_u = (f_vals[k + 1] - f_vals[k]) / dt
                    if slope_u < prev_slope:
                        slope_u = prev_slope
                    prev_slope = slope_u
                    c_list.append(float(slope_u))
                    ub_list.append(dt)
                    var_item_idx.append(i)
                    var_scales.append(1.0)

            if has_neg_A[i] and math.isinf(ub_i):
                ray_slope = max(
                    c_list[-1] if (var_item_idx and var_item_idx[-1] == i) else -np.inf,
                    float(asymptotic_slopes[i]),
                )
                c_list.append(float(ray_slope))
                ub_list.append(np.inf)
                var_item_idx.append(i)
                var_scales.append(1.0)

    n_vars = len(c_list)
    c_vec = np.asarray(c_list, dtype=np.float64)
    ub_vec = np.asarray(ub_list, dtype=np.float64)
    item_idx_arr = np.asarray(var_item_idx, dtype=np.int64)
    scale_arr = np.asarray(var_scales, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int8) if is_lattice else np.zeros(n_vars, dtype=np.int8)

    if n_vars == 0 or m_con == 0:
        A_csc = sparse.csc_matrix((m_con, n_vars), dtype=np.float64)
    else:
        # Build sparse matrix A_delta[:, v] = A[:, item_idx_arr[v]] * scale_arr[v]:
        A_dense_cols = A[:, item_idx_arr] * scale_arr[None, :]
        A_csc = sparse.csc_matrix(A_dense_cols)

    return c_vec, ub_vec, integrality, A_csc, b_rhs, item_idx_arr, scale_arr, any_coarse_lattice


def _reconstruct_x_from_deltas(
    deltas: np.ndarray,
    x_lb: np.ndarray,
    item_idx_arr: np.ndarray,
    scale_arr: np.ndarray,
) -> np.ndarray:
    x = x_lb.astype(np.float64).copy()
    if len(deltas) > 0:
        np.add.at(x, item_idx_arr, deltas * scale_arr)
    return x


def _broadcast_1d_param(
    val: Any,
    n: int,
    name: str,
    default_val: float,
    allow_inf: bool = False,
) -> np.ndarray:
    if val is None:
        return np.full(n, default_val, dtype=np.float64)
    if np.ndim(val) == 0:
        arr = np.full(n, float(val), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"{name} length mismatch: expected ({n},), got {arr.shape}.")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN values.")
    if not allow_inf and np.any(np.isinf(arr)):
        raise ValueError(f"{name} must be finite.")
    return arr


def solve_constrained_newsvendor(
    demand_distributions: Sequence[PredictiveDistribution] | pd.Series,
    selling_price: Sequence[float] | np.ndarray | float,
    purchase_cost: Sequence[float] | np.ndarray | float,
    shortage_penalty: Sequence[float] | np.ndarray | float,
    salvage_value: Sequence[float] | np.ndarray | float | None = None,
    *,
    A: np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    available_budget: float | None = None,
    x_min: np.ndarray | Sequence[float] | float | int | None = None,
    x_max: np.ndarray | Sequence[float] | float | int | None = None,
    case_pack: np.ndarray | Sequence[float] | float | int | None = None,
    shelf_life_distributions: Sequence[PredictiveDistribution | tuple[float, float] | None] | pd.Series | None = None,
    holding_cost: Sequence[float] | np.ndarray | float | None = None,
    quantile_rounding: str = "ceil",
    method: str = "auto",
    max_breakpoints: int = 48,
    max_iters: int = 200,
    tol: float = 1e-5,
    polish_discrete: bool = True,
    raise_on_infeasible: bool = False,
) -> NewsvendorResult:
    """
    Standalone & integrated multi-constraint multi-product newsvendor solver:

        minimize_{x}   sum_{i=1}^N f_i(x_i)
        subject to     A @ x <= b
                       x_min <= x <= x_max
                       x_i in {ceil(x_min_i / p_i) * p_i + m * p_i : m in Z_{>= 0}}  (discrete / case-pack mode)

    Per-item objective
    ------------------
    With underage cost ``C_{u,i} = p_i - c_i + b_i`` and salvage write-off ``c_i - v_i > 0``:
    - **Non-perishable** (``shelf_life_distributions[i] is None``):
          f_i(x_i) = C_{u,i} E[(D_i - x_i)^+] + (c_i - v_i + h_i) E[(x_i - D_i)^+]
    - **Perishable** (``shelf_life_distributions[i]`` gives demand ``D_i^{SL}`` over shelf life):
          f_i(x_i) = C_{u,i} E[(D_i - x_i)^+] + h_i E[(x_i - D_i)^+] + (c_i - v_i) E[(x_i - D_i^{SL})^+]

    Solver methods
    --------------
    - ``"auto"`` (default): Upfront ``O(M*N)`` feasibility & unconstrained checks -> 1D Numba
      bisection when ``M == 1, A >= 0`` -> pure Numba Optimal Distribution Algorithm (ODA,
      Perakis, Singhvi & Spantidakis, 2020) via coordinate 1D binary searches with Moreau-Yosida
      smoothing for discrete CDFs when ``M >= 2, A >= 0`` (plus zero-SOS2 HiGHS MILP polish on
      coarse case-pack knapsack gaps or mixed-sign ``A``).
    - ``"oda"`` (alias ``"lagrangian"``): Pure compiled Numba ODA dual coordinate 1D binary search
      + discrete primal lattice polish without invoking HiGHS (requires ``A >= 0``).
    - ``"highs"``: Convex incremental-delta LP/MILP solved directly via HiGHS (zero SOS2 or
      binary variables, with 2-pass coarse-to-unit-step local refinement).
    """
    m_norm = str(method).strip().lower()
    if m_norm == "lagrangian":
        m_norm = "oda"
    if m_norm not in ("auto", "oda", "highs"):
        raise ValueError(f"method must be 'auto', 'oda', 'highs', or 'lagrangian', got {method!r}.")

    r_norm = str(quantile_rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(
            f"quantile_rounding must be 'ceil', 'round', or 'none', got {quantile_rounding!r}."
        )
    if int(max_breakpoints) < 4:
        raise ValueError(f"max_breakpoints must be >= 4, got {max_breakpoints!r}.")

    demand_list = list(demand_distributions)
    n = len(demand_list)

    sp = _broadcast_1d_param(selling_price, n, "selling_price", 1.0)
    pc = _broadcast_1d_param(purchase_cost, n, "purchase_cost", 1.0)
    sh = _broadcast_1d_param(shortage_penalty, n, "shortage_penalty", 0.0)
    sv = _broadcast_1d_param(salvage_value, n, "salvage_value", 0.0)
    hc = _broadcast_1d_param(holding_cost, n, "holding_cost", 0.0)

    if n > 0:
        if np.any(sp <= 0.0):
            raise ValueError("selling_price must be strictly positive.")
        if np.any(pc <= 0.0):
            raise ValueError("purchase_cost must be strictly positive.")
        if np.any(sh < 0.0):
            raise ValueError("shortage_penalty must be non-negative.")
        if np.any(hc < 0.0):
            raise ValueError("holding_cost must be non-negative.")
        if np.any(sv >= pc):
            raise ValueError("salvage_value must be strictly less than purchase_cost.")

    # Normalize linear constraints A @ x <= b:
    A_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    if available_budget is not None:
        bud_f = float(available_budget)
        if math.isnan(bud_f):
            raise ValueError("available_budget must not be NaN.")
        if bud_f < 0.0:
            raise ValueError("available_budget must be non-negative.")
        if not math.isinf(bud_f):
            A_rows.append(pc.copy())
            b_vals.append(bud_f)

    if A is not None or b is not None:
        if A is None or b is None:
            raise ValueError("Both 'A' and 'b' must be provided together when specifying linear constraints.")
        A_arr = np.asarray(A, dtype=np.float64)
        if A_arr.ndim == 1:
            A_arr = A_arr[None, :]
        if A_arr.ndim != 2 or A_arr.shape[1] != n:
            raise ValueError(f"Expected constraint matrix A of shape (M, {n}), got {A_arr.shape}.")
        b_arr = np.atleast_1d(np.asarray(b, dtype=np.float64))
        if b_arr.ndim != 1 or len(b_arr) != A_arr.shape[0]:
            raise ValueError(
                f"Constraint RHS b length mismatch: expected ({A_arr.shape[0]},), got {b_arr.shape}."
            )
        if np.any(np.isnan(A_arr)) or np.any(np.isnan(b_arr)):
            raise ValueError("Constraint matrix A and RHS b must not contain NaN values.")
        if np.any(np.isinf(A_arr)):
            raise ValueError("Constraint matrix A must be finite.")
        for r_idx in range(A_arr.shape[0]):
            A_rows.append(A_arr[r_idx].copy())
            b_vals.append(float(b_arr[r_idx]))

    # Keep all original constraint indices (including +inf rows) for dual/slack reporting, while
    # filtering +inf rows only internally if needed; keeping finite rows directly:
    m_raw = len(b_vals)
    if m_raw == 0:
        A_mat = np.zeros((0, n), dtype=np.float64)
        b_vec = np.zeros(0, dtype=np.float64)
    else:
        A_mat = np.ascontiguousarray(np.vstack(A_rows), dtype=np.float64)
        b_vec = np.ascontiguousarray(np.asarray(b_vals, dtype=np.float64))

    # Box & lattice bounds:
    xmin_raw = _broadcast_1d_param(x_min, n, "x_min", 0.0)
    xmax_raw = _broadcast_1d_param(x_max, n, "x_max", np.inf, allow_inf=True)
    if np.any(xmin_raw < 0.0):
        raise ValueError("x_min must be non-negative.")
    if np.any(xmax_raw < 0.0):
        raise ValueError("x_max must be non-negative.")

    all_primary_discrete = all(isinstance(d, DiscreteDistribution) for d in demand_list)
    has_case_pack = case_pack is not None
    if has_case_pack:
        cp_arr = _broadcast_1d_param(case_pack, n, "case_pack", 1.0)
        if np.any(cp_arr <= 0.0):
            raise ValueError("case_pack values must be strictly positive.")
    else:
        cp_arr = np.ones(n, dtype=np.float64)

    is_lattice = has_case_pack or ((r_norm != "none") and all_primary_discrete)
    return_int_dtype = is_lattice and (r_norm != "none") and bool(
        np.all(np.abs(cp_arr - np.rint(cp_arr)) <= 1e-9)
    )
    if return_int_dtype:
        cp_arr = np.rint(cp_arr).astype(np.float64)

    if is_lattice:
        step_vec = np.ascontiguousarray(cp_arr, dtype=np.float64)
        x_lb = np.ceil((xmin_raw - 1e-12) / step_vec) * step_vec
        x_lb = np.maximum(0.0, x_lb)
        x_ub = np.where(
            np.isfinite(xmax_raw),
            np.floor((xmax_raw + 1e-12) / step_vec) * step_vec,
            np.inf,
        )
    else:
        step_vec = np.zeros(n, dtype=np.float64)
        x_lb = xmin_raw.copy()
        x_ub = xmax_raw.copy()

    def _finish_infeasible(
        msg: str,
        lhs_diag: np.ndarray | None = None,
        method_tag: str = "feasibility_check",
    ) -> NewsvendorResult:
        if raise_on_infeasible:
            raise ValueError(msg)
        if lhs_diag is None:
            lhs_out = np.full(m_raw, np.nan, dtype=np.float64)
            slack_out = np.full(m_raw, np.nan, dtype=np.float64)
            max_v = float("nan")
        else:
            lhs_out = lhs_diag.astype(np.float64)
            slack_out = b_vec - lhs_out
            max_v = float(np.max(np.maximum(0.0, lhs_out - b_vec))) if m_raw > 0 else 0.0
        return NewsvendorResult(
            x=np.full(n, np.nan, dtype=np.float64),
            status="infeasible",
            is_feasible=False,
            expected_cost=float("nan"),
            expected_profit=float("nan"),
            dual_variables=np.zeros(m_raw, dtype=np.float64),
            constraint_lhs=lhs_out,
            constraint_slack=slack_out,
            max_violation=max_v,
            method_used=method_tag,
            message=msg,
        )

    # Check 0: Empty portfolio (N == 0):
    if n == 0:
        if m_raw > 0 and np.any(b_vec < -1e-9):
            bad_m = int(np.argmin(b_vec))
            return _finish_infeasible(
                f"Infeasible empty problem: constraint {bad_m} has negative RHS b={b_vec[bad_m]:.4f} < 0.",
                lhs_diag=np.zeros(m_raw, dtype=np.float64),
            )
        return NewsvendorResult(
            x=np.empty(0, dtype=np.int64 if return_int_dtype else np.float64),
            status="optimal",
            is_feasible=True,
            expected_cost=0.0,
            expected_profit=0.0,
            dual_variables=np.zeros(m_raw, dtype=np.float64),
            constraint_lhs=np.zeros(m_raw, dtype=np.float64),
            constraint_slack=b_vec.copy(),
            max_violation=0.0,
            method_used="unconstrained",
            message="Optimal (empty product portfolio).",
        )

    # Check 1: Box / case-pack lattice bounds x_lb <= x_ub:
    bad_box = np.flatnonzero(x_lb > x_ub + 1e-12)
    if len(bad_box) > 0:
        idx0 = int(bad_box[0])
        return _finish_infeasible(
            f"Infeasible bounds for item {idx0}: effective lower bound {x_lb[idx0]:.4g} "
            f"(from x_min={xmin_raw[idx0]:.4g}, case_pack={cp_arr[idx0]:.4g}) exceeds "
            f"effective upper bound {x_ub[idx0]:.4g} (from x_max={xmax_raw[idx0]:.4g})."
        )

    # Check 2: Upfront O(M*N) row-wise lower-bound capacity check:
    feas_tol_vec = np.where(np.isfinite(b_vec), float(tol) * np.maximum(1.0, np.abs(b_vec)) * 1e-3, 0.0)
    feas_tol_vec = np.maximum(feas_tol_vec, 1e-9)
    if m_raw > 0:
        if np.any(b_vec == -np.inf):
            bad_m = int(np.flatnonzero(b_vec == -np.inf)[0])
            return _finish_infeasible(f"Infeasible: constraint {bad_m} has b = -inf.")
        A_pos = np.maximum(A_mat, 0.0)
        A_neg = np.minimum(A_mat, 0.0)
        with np.errstate(invalid="ignore", over="ignore"):
            neg_contrib = np.where(A_neg < 0.0, A_neg * x_ub[None, :], 0.0)
        min_row_lhs = A_pos @ x_lb + np.sum(neg_contrib, axis=1)
        viol_rows = np.flatnonzero(np.isfinite(b_vec) & (min_row_lhs > b_vec + feas_tol_vec))
        if len(viol_rows) > 0:
            m0 = int(viol_rows[0])
            lhs_at_lb = A_mat @ x_lb
            return _finish_infeasible(
                f"Infeasible: minimum feasible resource usage on constraint {m0} is "
                f"{min_row_lhs[m0]:.4f} > capacity b[{m0}]={b_vec[m0]:.4f} "
                f"(violation={min_row_lhs[m0] - b_vec[m0]:.4f}).",
                lhs_diag=lhs_at_lb,
            )

    # Filter out trivial +inf constraint rows for active optimization, then map duals back:
    active_con_idx = np.flatnonzero(np.isfinite(b_vec)) if m_raw > 0 else np.empty(0, dtype=np.int64)
    A_act = np.ascontiguousarray(A_mat[active_con_idx], dtype=np.float64)
    b_act = np.ascontiguousarray(b_vec[active_con_idx], dtype=np.float64)
    tol_act = np.ascontiguousarray(feas_tol_vec[active_con_idx], dtype=np.float64)
    m_act = len(active_con_idx)

    # Prepare shelf-life distributions & economic coefficients:
    if shelf_life_distributions is None:
        sl_list: list[PredictiveDistribution | tuple[float, float] | None] = [None] * n
    else:
        sl_list = list(shelf_life_distributions)
        if len(sl_list) != n:
            raise ValueError(
                f"shelf_life_distributions length mismatch: expected {n}, got {len(sl_list)}."
            )

    has_sl = np.array([d is not None for d in sl_list], dtype=bool)
    cu_vec = np.ascontiguousarray(sp - pc + sh, dtype=np.float64)
    co_vec = np.ascontiguousarray(np.where(has_sl, hc, (pc - sv) + hc), dtype=np.float64)
    cu_plus_co_vec = np.ascontiguousarray(np.maximum(0.0, cu_vec + co_vec), dtype=np.float64)
    cexp_vec = np.ascontiguousarray(np.where(has_sl, pc - sv, 0.0), dtype=np.float64)
    asymptotic_slopes = -cu_vec + cu_plus_co_vec + cexp_vec

    (
        p_tags, p_means, p_q9995, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin,
        p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
    ) = _pack_distribution_slots(demand_list)
    (
        s_tags, s_means, s_q9995, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin,
        s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    ) = _pack_distribution_slots(sl_list)

    use_round_adj = bool(is_lattice and (r_norm == "round") and np.all(step_vec == 1.0))
    q9995_top = np.maximum(p_q9995, s_q9995)
    search_cap = np.maximum(x_lb + np.maximum(100.0, 20.0 * step_vec), 4.0 * q9995_top + 100.0)
    search_cap = np.where(np.isfinite(x_ub), x_ub, search_cap)
    init_hi = np.minimum(search_cap, np.maximum(x_lb + np.maximum(1.0, step_vec), q9995_top))

    packed_args = (
        cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    )

    def _finalize_optimal(
        x_sol_float: np.ndarray,
        duals_act: np.ndarray,
        method_tag: str,
        msg: str = "Optimal solution found.",
        x_unc_ref: np.ndarray | None = None,
    ) -> NewsvendorResult:
        if is_lattice:
            x_clean = x_lb + np.rint((x_sol_float - x_lb) / step_vec) * step_vec
            x_clean = np.clip(x_clean, x_lb, x_ub)
        else:
            x_clean = np.clip(x_sol_float, x_lb, x_ub)

        total_cost = float(_eval_total_cost_numba(x_clean, *packed_args))
        base_margin = float(np.dot(sp - pc, p_means))
        total_profit = base_margin - total_cost

        full_duals = np.zeros(m_raw, dtype=np.float64)
        clean_act_duals = np.maximum(0.0, duals_act) if m_act > 0 else np.zeros(0, dtype=np.float64)
        if m_act > 0:
            full_duals[active_con_idx] = clean_act_duals

        hi_hint = x_unc_ref if x_unc_ref is not None else init_hi
        if m_act == 0 or not np.any(clean_act_duals > 0.0):
            if not use_round_adj:
                dual_lb = total_cost if method_tag == "unconstrained" else float(
                    _eval_lagrangian_dual_bound_numba(
                        A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                    )
                )
            else:
                dual_lb = float(
                    _eval_lagrangian_dual_bound_numba(
                        A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                    )
                )
        else:
            dual_lb = float(
                _eval_lagrangian_dual_bound_numba(
                    A_act, b_act, clean_act_duals, x_lb, x_ub, step_vec, hi_hint, search_cap, *packed_args
                )
            )
        if dual_lb > total_cost:
            dual_lb = total_cost
        opt_gap = max(0.0, total_cost - dual_lb) / max(1.0, abs(total_cost))
        if opt_gap < 1e-12:
            opt_gap = 0.0

        lhs_full = (A_mat @ x_clean) if m_raw > 0 else np.zeros(0, dtype=np.float64)
        slack_full = b_vec - lhs_full
        max_v = float(np.max(np.maximum(0.0, lhs_full[active_con_idx] - b_act))) if m_act > 0 else 0.0
        if max_v <= float(np.max(tol_act)) if m_act > 0 else True:
            if max_v < 1e-12:
                max_v = 0.0

        x_out = np.rint(x_clean).astype(np.int64) if return_int_dtype else x_clean.astype(np.float64)
        return NewsvendorResult(
            x=x_out,
            status="optimal",
            is_feasible=True,
            expected_cost=total_cost,
            expected_profit=total_profit,
            dual_variables=full_duals,
            constraint_lhs=lhs_full,
            constraint_slack=slack_full,
            max_violation=max_v,
            method_used=method_tag,
            message=msg,
            dual_lower_bound=dual_lb,
            optimality_gap=opt_gap,
        )

    # Evaluate unconstrained (box/lattice-constrained, lambda=0) minimizer x_unc:
    zero_gamma = np.zeros(n, dtype=np.float64)
    x_unc = _solve_all_items_penalized_numba(
        zero_gamma, x_lb, x_ub, step_vec, init_hi, search_cap, use_round_adj, *packed_args
    )

    if m_act == 0:
        return _finalize_optimal(x_unc, np.zeros(0, dtype=np.float64), "unconstrained", x_unc_ref=x_unc)

    lhs_unc = A_act @ x_unc
    if np.all(lhs_unc <= b_act + tol_act):
        return _finalize_optimal(
            x_unc,
            np.zeros(m_act, dtype=np.float64),
            "unconstrained",
            msg="Unconstrained newsvendor solution satisfies all capacity constraints.",
            x_unc_ref=x_unc,
        )

    all_nonneg_A = bool(np.all(A_act >= 0.0))
    has_neg_A_per_item = np.any(A_act < 0.0, axis=0)

    if m_norm == "oda" and not all_nonneg_A:
        raise ValueError(
            "ODA dual coordinate bisection requires a non-negative constraint matrix A >= 0; "
            "use method='auto' or method='highs' when A contains negative entries."
        )

    # Fast Path: 1D non-negative constraint (M == 1, A >= 0) in "auto" or "oda" mode
    # (except continuous mode over DiscreteDistribution atoms where LP/ODA gives exact fractional split):
    use_1d_bisect = (
        m_act == 1
        and all_nonneg_A
        and m_norm in ("auto", "oda")
        and (is_lattice or not all_primary_discrete)
    )
    if use_1d_bisect:
        x_1d, lam_1d = _bisect_1d_constrained_numba(
            A_act[0],
            float(b_act[0]),
            x_lb,
            x_ub,
            step_vec,
            x_unc,
            search_cap,
            use_round_adj,
            int(max_iters),
            float(tol),
            *packed_args,
        )
        lam_arr = np.array([lam_1d], dtype=np.float64)
        if is_lattice and polish_discrete:
            x_1d = _primal_polish_lattice_numba(
                x_1d, A_act, b_act, lam_arr, x_lb, x_ub, step_vec, tol_act, True, *packed_args
            )
        return _finalize_optimal(x_1d, lam_arr, "bisection_1d", x_unc_ref=x_unc)

    def _eval_item_cost_py(idx_i: int, x_val: float) -> float:
        return float(_eval_item_cost_numba(idx_i, x_val, *packed_args, use_round_adj))

    disc_kink_steps = np.where(
        (p_tags == _SLOT_DISCRETE)
        & ((s_tags == _SLOT_NONE) | ((s_tags == _SLOT_DISCRETE) & (s_dbin == p_dbin))),
        p_dbin.astype(np.float64),
        0.0,
    )

    # Helper to run zero-SOS2 Incremental-Delta HiGHS LP and/or 2-pass MILP:
    def _run_highs_solver(solve_milp: bool) -> tuple[bool, np.ndarray, np.ndarray, str, str]:
        c_vec, ub_vec, integ, A_csc, b_rhs, item_idx_arr, scale_arr, any_coarse = _build_incremental_pwl_model(
            A=A_act,
            b=b_act,
            x_lb=x_lb,
            x_ub=x_ub,
            step_vec=step_vec,
            x_unc=x_unc,
            q9995_top=q9995_top,
            has_neg_A=has_neg_A_per_item,
            is_lattice=is_lattice,
            max_breakpoints=int(max_breakpoints),
            eval_item_cost_fn=_eval_item_cost_py,
            asymptotic_slopes=asymptotic_slopes,
            disc_kink_steps=disc_kink_steps,
        )
        if len(c_vec) == 0:
            if np.all(b_rhs >= -tol_act):
                return True, x_lb.copy(), np.zeros(m_act, dtype=np.float64), "highs_lp", "Optimal (fixed bounds)."
            return False, x_lb.copy(), np.zeros(m_act, dtype=np.float64), "highs_lp", "Infeasible fixed bounds."

        bounds_lp = list(zip(np.zeros(len(c_vec), dtype=np.float64), ub_vec))
        lp_res = optimize.linprog(
            c=c_vec,
            A_ub=A_csc,
            b_ub=b_rhs,
            bounds=bounds_lp,
            method="highs",
        )
        if not lp_res.success:
            return (
                False,
                x_lb.copy(),
                np.zeros(m_act, dtype=np.float64),
                "highs_lp",
                f"Infeasible linear constraints certified by HiGHS LP ({lp_res.message}).",
            )

        marg = getattr(lp_res.ineqlin, "marginals", None)
        duals = np.maximum(0.0, -np.asarray(marg, dtype=np.float64)) if marg is not None else np.zeros(m_act)
        x_lp = _reconstruct_x_from_deltas(np.asarray(lp_res.x, dtype=np.float64), x_lb, item_idx_arr, scale_arr)

        if not solve_milp:
            if not is_lattice and (bool(np.any(disc_kink_steps <= 0.0)) or any_coarse):
                c2, ub2, _, A2, b2, idx2, sc2, _ = _build_incremental_pwl_model(
                    A=A_act,
                    b=b_act,
                    x_lb=x_lb,
                    x_ub=x_ub,
                    step_vec=step_vec,
                    x_unc=x_unc,
                    q9995_top=q9995_top,
                    has_neg_A=has_neg_A_per_item,
                    is_lattice=False,
                    max_breakpoints=int(max_breakpoints),
                    eval_item_cost_fn=_eval_item_cost_py,
                    asymptotic_slopes=asymptotic_slopes,
                    disc_kink_steps=disc_kink_steps,
                    zoom_centers=x_lp,
                    zoom_radius_steps=16,
                )
                lp2 = optimize.linprog(
                    c=c2,
                    A_ub=A2,
                    b_ub=b2,
                    bounds=list(zip(np.zeros(len(c2)), ub2)),
                    method="highs",
                )
                if lp2.success:
                    x_lp = _reconstruct_x_from_deltas(np.asarray(lp2.x, dtype=np.float64), x_lb, idx2, sc2)
                    m2 = getattr(lp2.ineqlin, "marginals", None)
                    if m2 is not None:
                        duals = np.maximum(0.0, -np.asarray(m2, dtype=np.float64))
            return True, x_lp, duals, "highs_lp", "Optimal LP solution."

        # Scale MIP relative gap for shifted objective F(x) - F(x_lb) while keeping branch-and-bound
        # responsive on large N >= 200 multi-knapsack portfolios:
        milp_opts: dict[str, Any] = {
            "mip_rel_gap": 5e-5 if n <= 150 else 1e-4,
            "time_limit": 15.0,
        }
        milp_con = optimize.LinearConstraint(A_csc, -np.inf, b_rhs)
        milp_bounds = optimize.Bounds(np.zeros(len(c_vec), dtype=np.float64), ub_vec)
        milp_res = optimize.milp(
            c=c_vec,
            integrality=integ,
            bounds=milp_bounds,
            constraints=milp_con,
            options=milp_opts,
        )
        timed_out_1 = int(getattr(milp_res, "status", -1)) == 1
        has_incumbent = (milp_res.x is not None) and (bool(milp_res.success) or timed_out_1)
        if not has_incumbent:
            if timed_out_1 and all_nonneg_A:
                x_milp = x_lb + np.floor((x_lp - x_lb + 1e-9) / step_vec) * step_vec
                x_milp = np.clip(x_milp, x_lb, x_ub)
                x_milp = _primal_polish_lattice_numba(
                    x_milp, A_act, b_act, duals, x_lb, x_ub, step_vec, tol_act, bool(polish_discrete), *packed_args
                )
                return True, x_milp, duals, "highs_milp", "Feasible MILP fallback solution (time limit reached)."
            return (
                False,
                x_lb.copy(),
                duals,
                "highs_milp",
                f"Infeasible integer/case-pack constraints certified by HiGHS MILP ({milp_res.message}).",
            )
        x_milp = _reconstruct_x_from_deltas(np.asarray(milp_res.x, dtype=np.float64), x_lb, item_idx_arr, scale_arr)

        if any_coarse:
            c2, ub2, integ2, A2, b2, idx2, sc2, _ = _build_incremental_pwl_model(
                A=A_act,
                b=b_act,
                x_lb=x_lb,
                x_ub=x_ub,
                step_vec=step_vec,
                x_unc=x_unc,
                q9995_top=q9995_top,
                has_neg_A=has_neg_A_per_item,
                is_lattice=True,
                max_breakpoints=int(max_breakpoints),
                eval_item_cost_fn=_eval_item_cost_py,
                asymptotic_slopes=asymptotic_slopes,
                disc_kink_steps=disc_kink_steps,
                zoom_centers=x_milp,
                zoom_radius_steps=16,
            )
            milp2 = optimize.milp(
                c=c2,
                integrality=integ2,
                bounds=optimize.Bounds(np.zeros(len(c2), dtype=np.float64), ub2),
                constraints=optimize.LinearConstraint(A2, -np.inf, b2),
                options=milp_opts,
            )
            if (milp2.x is not None) and (bool(milp2.success) or int(getattr(milp2, "status", -1)) == 1):
                x_milp = _reconstruct_x_from_deltas(np.asarray(milp2.x, dtype=np.float64), x_lb, idx2, sc2)

        return True, x_milp, duals, "highs_milp", "Optimal MILP solution."

    # Direct HiGHS mode, mixed-sign A, or continuous fractional LP over discrete atoms in "auto":
    if m_norm == "highs" or (not all_nonneg_A) or (m_norm == "auto" and not is_lattice and all_primary_discrete):
        ok, x_h, duals_h, tag_h, msg_h = _run_highs_solver(solve_milp=is_lattice)
        if not ok:
            return _finish_infeasible(msg_h, lhs_diag=A_mat @ x_lb, method_tag=tag_h)
        return _finalize_optimal(x_h, duals_h, tag_h, msg=msg_h, x_unc_ref=x_unc)

    # Pure Compiled Numba ODA (Perakis, Singhvi & Spantidakis, 2020) for A >= 0:
    x_smooth, lam_opt = _solve_oda_constrained_numba(
        A_act,
        b_act,
        x_lb,
        x_ub,
        step_vec,
        x_unc,
        tol_act,
        is_lattice,
        all_primary_discrete,
        use_round_adj,
        int(max_iters),
        float(tol),
        *packed_args,
    )

    if is_lattice:
        # Candidate 1: Guaranteed-feasible lattice floor of smooth ODA iterate + marginal slack fill-in:
        x_floor = x_lb + np.floor((x_smooth - x_lb + 1e-9) / step_vec) * step_vec
        x_floor = np.clip(x_floor, x_lb, np.minimum(x_ub, np.maximum(x_lb, x_unc)))
        x_cand = _primal_polish_lattice_numba(
            x_floor,
            A_act,
            b_act,
            lam_opt,
            x_lb,
            x_ub,
            step_vec,
            tol_act,
            bool(polish_discrete),
            *packed_args,
        )

        # Candidate 2: Exact discrete subproblem minimizer at lam_opt + repair/fill-in:
        gamma_opt = A_act.T @ lam_opt
        x_jump = _solve_all_items_penalized_numba(
            gamma_opt, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj, *packed_args
        )
        x_jump = _primal_polish_lattice_numba(
            x_jump,
            A_act,
            b_act,
            lam_opt,
            x_lb,
            x_ub,
            step_vec,
            tol_act,
            bool(polish_discrete),
            *packed_args,
        )
        if np.all((A_act @ x_jump) <= b_act + tol_act):
            if _eval_total_cost_numba(x_jump, *packed_args) < _eval_total_cost_numba(x_cand, *packed_args) - 1e-12:
                x_cand = x_jump

        res_oda = _finalize_optimal(
            x_cand,
            lam_opt,
            "oda",
            msg="Optimal ODA discrete lattice solution.",
            x_unc_ref=x_unc,
        )

        # On small/medium coarse case-pack instances in "auto" mode where combinatorial knapsack
        # swaps leave an integrality gap > 0.5%, refine via zero-SOS2 HiGHS MILP:
        if m_norm == "auto" and np.any(step_vec > 1.0) and n <= 2000 and res_oda.optimality_gap > 5e-3:
            ok_m, x_m, duals_m, tag_m, msg_m = _run_highs_solver(solve_milp=True)
            if ok_m:
                res_milp = _finalize_optimal(x_m, lam_opt if np.any(lam_opt > 0.0) else duals_m, tag_m, msg=msg_m, x_unc_ref=x_unc)
                if res_milp.expected_cost < res_oda.expected_cost - 1e-9:
                    return res_milp
        return res_oda

    return _finalize_optimal(
        x_smooth,
        lam_opt,
        "oda",
        msg="Optimal ODA continuous solution.",
        x_unc_ref=x_unc,
    )


def _resolve_df_vector_or_scalar(
    sub_df: pd.DataFrame,
    spec: Any,
    full_len: int,
    pos_idx: np.ndarray | None,
    name: str,
) -> Any:
    """Resolve scalar, column-name ``str``, or 1D array specification on ``sub_df``."""
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec not in sub_df.columns:
            raise ValueError(f"{name} column {spec!r} not found in DataFrame.")
        return sub_df[spec].to_numpy(dtype=np.float64)
    if np.ndim(spec) == 0:
        return float(spec)
    arr = np.asarray(spec, dtype=np.float64)
    if len(arr) == len(sub_df):
        return arr
    if pos_idx is not None and len(arr) == full_len:
        return arr[pos_idx]
    raise ValueError(
        f"{name} length mismatch: got {len(arr)}, expected {len(sub_df)} (group size) or {full_len} (DataFrame size)."
    )


def _solve_constrained_newsvendor_df(
    df: pd.DataFrame,
    *,
    total_budget: float | dict[object, float] | None = float("inf"),
    constraints: dict[str, float | dict[object, float]] | None = None,
    A: np.ndarray | Sequence[Sequence[float]] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    x_min: float | int | str | Sequence[float] | np.ndarray | None = None,
    x_max: float | int | str | Sequence[float] | np.ndarray | None = None,
    case_pack: float | int | str | Sequence[float] | np.ndarray | None = None,
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None = None,
    shelf_life_dist_col: str = "shelf_life_distribution",
    clt_threshold: int = 30,
    holding_cost: float | str | Sequence[float] | np.ndarray | None = None,
    out_col_name: str = "target_inventory",
    group_cols: list[str] | None = None,
    quantile_rounding: str = "ceil",
    method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_constrained_newsvendor`, supporting store/period
    grouping, column-mapped multi-resource ``constraints={"volume": 100.0, ...}``, Type-1 MOQ
    floor ``x_min``, ``case_pack``, and ``shelf_life`` perishability.
    """
    work_df = df
    if shelf_life_dist_col not in work_df.columns and shelf_life is not None:
        work_df = compute_shelf_life_demand(
            work_df,
            shelf_life=shelf_life,
            clt_threshold=clt_threshold,
            out_col=shelf_life_dist_col,
        )

    has_salvage = "salvage_value" in work_df.columns
    has_sl_col = shelf_life_dist_col in work_df.columns
    full_len = len(work_df)

    drop_cols = [c for c in ("demand_distribution", shelf_life_dist_col) if c in work_df.columns]
    result_df = work_df.drop(columns=drop_cols).copy()

    def _solve_group(sub: pd.DataFrame, group_key: object, pos_idx: np.ndarray | None) -> NewsvendorResult:
        grp_budget = (
            None
            if total_budget is None
            else _resolve_group_budget(total_budget, group_key, sub)
        )
        A_rows_g: list[np.ndarray] = []
        b_vals_g: list[float] = []
        if constraints:
            for col_name, cap_spec in constraints.items():
                if col_name not in sub.columns:
                    raise ValueError(f"Constraint resource column {col_name!r} not found in DataFrame.")
                cap_val = _resolve_group_budget(cap_spec, group_key, sub)
                A_rows_g.append(sub[col_name].to_numpy(dtype=np.float64))
                b_vals_g.append(float(cap_val))
        if A is not None or b is not None:
            if A is None or b is None:
                raise ValueError("Both 'A' and 'b' must be supplied together.")
            A_raw = np.asarray(A, dtype=np.float64)
            if A_raw.ndim == 1:
                A_raw = A_raw[None, :]
            if A_raw.shape[1] == len(sub):
                A_sub = A_raw
            elif pos_idx is not None and A_raw.shape[1] == full_len:
                A_sub = A_raw[:, pos_idx]
            else:
                raise ValueError(
                    f"Matrix A has {A_raw.shape[1]} columns, expected group size {len(sub)}."
                )
            b_raw = np.atleast_1d(np.asarray(b, dtype=np.float64))
            for r_i in range(A_sub.shape[0]):
                A_rows_g.append(A_sub[r_i])
                b_vals_g.append(float(b_raw[r_i]))

        A_g = np.vstack(A_rows_g) if A_rows_g else None
        b_g = np.asarray(b_vals_g, dtype=np.float64) if b_vals_g else None

        xmin_g = _resolve_df_vector_or_scalar(sub, x_min, full_len, pos_idx, "x_min")
        xmax_g = _resolve_df_vector_or_scalar(sub, x_max, full_len, pos_idx, "x_max")
        cp_g = _resolve_df_vector_or_scalar(sub, case_pack, full_len, pos_idx, "case_pack")
        hc_g = _resolve_df_vector_or_scalar(sub, holding_cost, full_len, pos_idx, "holding_cost")
        if hc_g is None and "unit_holding_cost" in sub.columns:
            hc_g = sub["unit_holding_cost"].to_numpy(dtype=np.float64)

        res = solve_constrained_newsvendor(
            demand_distributions=sub["demand_distribution"],
            selling_price=sub["sell_price"].to_numpy(dtype=np.float64),
            purchase_cost=sub["purchase_cost"].to_numpy(dtype=np.float64),
            shortage_penalty=sub["shortage_penalty"].to_numpy(dtype=np.float64),
            salvage_value=sub["salvage_value"].to_numpy(dtype=np.float64) if has_salvage else None,
            A=A_g,
            b=b_g,
            available_budget=grp_budget,
            x_min=xmin_g,
            x_max=xmax_g,
            case_pack=cp_g,
            shelf_life_distributions=sub[shelf_life_dist_col] if has_sl_col else None,
            holding_cost=hc_g,
            quantile_rounding=quantile_rounding,
            method=method,
            polish_discrete=polish_discrete,
            raise_on_infeasible=False,
        )
        if not res.is_feasible and raise_on_infeasible:
            prefix = f"Group {group_key!r}: " if group_key is not None else ""
            raise ValueError(f"{prefix}{res.message}")
        return res

    has_dict_cap = isinstance(total_budget, dict) or any(
        isinstance(v, dict) for v in (constraints or {}).values()
    )
    if group_cols is not None:
        valid_group_cols = [c for c in group_cols if c in work_df.columns]
        if valid_group_cols and (
            work_df[valid_group_cols].drop_duplicates().shape[0] > 1 or has_dict_cap
        ):
            pos_df = work_df[valid_group_cols].reset_index(drop=True)
            groups = list(pos_df.groupby(valid_group_cols, observed=True).indices.items())
            group_results: dict[object, NewsvendorResult] = {}
            out_chunks: list[tuple[np.ndarray, np.ndarray]] = []
            any_float = False
            for group_key, pos_idx in groups:
                sub = work_df.iloc[pos_idx]
                res_g = _solve_group(sub, group_key, pos_idx)
                group_results[group_key] = res_g
                if res_g.x.dtype.kind == "f":
                    any_float = True
                out_chunks.append((pos_idx, res_g.x))

            out_arr = np.empty(full_len, dtype=np.float64 if any_float else np.int64)
            for pos_idx, x_g in out_chunks:
                out_arr[pos_idx] = x_g
            result_df[out_col_name] = out_arr
            result_df.attrs["newsvendor_results"] = group_results
            return result_df

    res_single = _solve_group(work_df, None, None)
    result_df[out_col_name] = res_single.x
    result_df.attrs["newsvendor_result"] = res_single
    return result_df


def solve_constrained_newsvendor_kings(
    mu_ddlt: Sequence[float] | np.ndarray,
    sigma_king: Sequence[float] | np.ndarray,
    selling_price: Sequence[float] | np.ndarray | float,
    purchase_cost: Sequence[float] | np.ndarray | float,
    shortage_penalty: Sequence[float] | np.ndarray | float,
    salvage_value: Sequence[float] | np.ndarray | float | None = None,
    *,
    A: np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    available_budget: float | None = None,
    x_min: np.ndarray | Sequence[float] | float | int | None = None,
    x_max: np.ndarray | Sequence[float] | float | int | None = None,
    case_pack: np.ndarray | Sequence[float] | float | int | None = None,
    shelf_life_distributions: Sequence[PredictiveDistribution | tuple[float, float] | None] | pd.Series | None = None,
    holding_cost: Sequence[float] | np.ndarray | float | None = None,
    rounding: str = "round",
    method: str = "auto",
    max_breakpoints: int = 48,
    max_iters: int = 200,
    tol: float = 1e-5,
    polish_discrete: bool = True,
    raise_on_infeasible: bool = False,
) -> NewsvendorResult:
    """
    Multi-constraint multi-product newsvendor solver backed by **King's / Forecast-King's
    zero-rectified Gaussian DDLT distributions** ``D_{+,i} = max(0, N(mu_ddlt_i, sigma_king_i^2))``:

        minimize_{x}   sum_{i=1}^N f_i(x_i)
        subject to     A @ x <= b
                       x_min <= x <= x_max

    Because :class:`GaussianDemandDistribution` has an analytically invertible continuous CDF on
    ``(0, +inf)``, ``method="oda"`` (and ``method="auto"`` for ``A >= 0``) executes Perakis,
    Singhvi & Spantidakis (2020) Optimal Distribution Algorithm (ODA) in compiled Numba.
    """
    r_norm = str(rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    if r_norm not in ("ceil", "round", "none"):
        raise ValueError(f"rounding must be 'ceil', 'round', or 'none', got {rounding!r}.")

    mu_arr = np.ascontiguousarray(mu_ddlt, dtype=np.float64)
    sigma_arr = np.ascontiguousarray(sigma_king, dtype=np.float64)
    if mu_arr.ndim != 1 or sigma_arr.ndim != 1 or len(mu_arr) != len(sigma_arr):
        raise ValueError(
            f"mu_ddlt and sigma_king must be 1D arrays of equal length, got {mu_arr.shape} and {sigma_arr.shape}."
        )
    if np.any(np.isnan(mu_arr)) or np.any(np.isnan(sigma_arr)):
        raise ValueError("mu_ddlt and sigma_king must not contain NaN values.")
    if np.any(mu_arr < 0.0) or np.any(sigma_arr < 0.0):
        raise ValueError("mu_ddlt and sigma_king must be non-negative.")

    gauss_dists = [
        GaussianDemandDistribution(float(mu_arr[i]), float(sigma_arr[i]))
        for i in range(len(mu_arr))
    ]
    eff_case_pack = (1 if (case_pack is None and r_norm != "none") else case_pack)
    return solve_constrained_newsvendor(
        demand_distributions=gauss_dists,
        selling_price=selling_price,
        purchase_cost=purchase_cost,
        shortage_penalty=shortage_penalty,
        salvage_value=salvage_value,
        A=A,
        b=b,
        available_budget=available_budget,
        x_min=x_min,
        x_max=x_max,
        case_pack=eff_case_pack,
        shelf_life_distributions=shelf_life_distributions,
        holding_cost=holding_cost,
        quantile_rounding=r_norm,
        method=method,
        max_breakpoints=max_breakpoints,
        max_iters=max_iters,
        tol=tol,
        polish_discrete=polish_discrete,
        raise_on_infeasible=raise_on_infeasible,
    )


def _solve_constrained_newsvendor_kings_df(
    df: pd.DataFrame,
    mu_ddlt: np.ndarray,
    sigma_king: np.ndarray,
    *,
    total_budget: float | dict[object, float] | None = float("inf"),
    constraints: dict[str, float | dict[object, float]] | None = None,
    A: np.ndarray | Sequence[Sequence[float]] | None = None,
    b: np.ndarray | Sequence[float] | float | None = None,
    x_min: float | int | str | Sequence[float] | np.ndarray | None = None,
    x_max: float | int | str | Sequence[float] | np.ndarray | None = None,
    case_pack: float | int | str | Sequence[float] | np.ndarray | None = None,
    shelf_life: int | float | str | Sequence[float | int | None] | np.ndarray | None = None,
    shelf_life_dist_col: str = "shelf_life_distribution",
    clt_threshold: int = 30,
    holding_cost: float | str | Sequence[float] | np.ndarray | None = None,
    period_mu: np.ndarray | None = None,
    period_std: np.ndarray | None = None,
    out_col_name: str = "target_inventory",
    group_cols: list[str] | None = None,
    rounding: str = "round",
    method: str = "auto",
    polish_discrete: bool = True,
    raise_on_infeasible: bool = True,
) -> pd.DataFrame:
    """
    DataFrame wrapper around :func:`solve_constrained_newsvendor_kings` supporting per-store/period
    grouping, multi-resource ``constraints``, ``x_min``, ``x_max``, ``case_pack``, ``holding_cost``,
    and ``shelf_life`` perishability.
    """
    mu_arr = np.asarray(mu_ddlt, dtype=np.float64)
    sig_arr = np.asarray(sigma_king, dtype=np.float64)
    work_df = df.copy()
    if shelf_life_dist_col not in work_df.columns and shelf_life is not None:
        try:
            work_df = compute_shelf_life_demand(
                work_df,
                shelf_life=shelf_life,
                clt_threshold=clt_threshold,
                out_col=shelf_life_dist_col,
            )
        except ValueError:
            if period_mu is None or period_std is None:
                raise
            sl_arr = _resolve_shelf_life_array(work_df, shelf_life)
            p_mu = np.asarray(period_mu, dtype=np.float64)
            p_sd = np.asarray(period_std, dtype=np.float64)
            work_df[shelf_life_dist_col] = [
                (
                    GaussianDemandDistribution(
                        max(0.0, float(sl_arr[i]) * float(p_mu[i])),
                        math.sqrt(max(0.0, float(sl_arr[i]))) * max(0.0, float(p_sd[i])),
                    )
                    if sl_arr[i] > 0
                    else None
                )
                for i in range(len(work_df))
            ]

    r_norm = str(rounding).strip().lower()
    if r_norm in ("exact", "continuous"):
        r_norm = "none"
    eff_cp = (1 if (case_pack is None and r_norm != "none") else case_pack)

    work_df["demand_distribution"] = [
        GaussianDemandDistribution(float(mu_arr[i]), float(sig_arr[i]))
        for i in range(len(work_df))
    ]
    return _solve_constrained_newsvendor_df(
        work_df,
        total_budget=total_budget,
        constraints=constraints,
        A=A,
        b=b,
        x_min=x_min,
        x_max=x_max,
        case_pack=eff_cp,
        shelf_life=None,
        shelf_life_dist_col=shelf_life_dist_col,
        clt_threshold=clt_threshold,
        holding_cost=holding_cost,
        out_col_name=out_col_name,
        group_cols=group_cols,
        quantile_rounding=r_norm,
        method=method,
        polish_discrete=polish_discrete,
        raise_on_infeasible=raise_on_infeasible,
    )

