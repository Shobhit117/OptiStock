"""Shelf-life & perishable mixture demand distribution builders."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange

from opti_stock.ddlt import DDLTCalculator, DEFAULT_SUPPORT_TOL, _quantiles_to_pmf_numba
from opti_stock.distributions.discrete import DiscreteDistribution, PredictiveDistribution
from opti_stock.inventory.newsvendor.gaussian import GaussianDemandDistribution
from opti_stock.inventory.newsvendor.slots import (
    _eval_slot_cdf_numba,
    _pack_distribution_slots,
)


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
