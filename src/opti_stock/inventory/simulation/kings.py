"""King's formula and Forecast-King's target inventory computation."""
from __future__ import annotations

import logging
import math
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from opti_stock._panel import DenseHistory
from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.time_granularity import parse_time_granularity

logger = logging.getLogger(__name__)


def _lead_time_mean_var_vectors(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int,
    lead_time_keys: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve per-row expected lead time ``E[L]`` and lead-time variance ``Var(L)`` for ``df``.
    """
    n_rows = len(df)
    if isinstance(lead_time, (int, float, np.integer, np.floating)):
        return np.full(n_rows, float(lead_time), dtype=np.float64), np.zeros(n_rows, dtype=np.float64)

    def _moments(d: DiscreteDistribution) -> tuple[float, float]:
        sup = d.min + np.arange(len(d.pmf), dtype=np.float64) * d.bin_size
        mu = float(np.dot(sup, d.pmf))
        var = float(np.dot((sup - mu) ** 2, d.pmf))
        return mu, var

    if isinstance(lead_time, DiscreteDistribution) or not lead_time_keys:
        d = lead_time if isinstance(lead_time, DiscreteDistribution) else next(iter(lead_time.values()))
        mu_l, var_l = _moments(d)
        return np.full(n_rows, mu_l, dtype=np.float64), np.full(n_rows, var_l, dtype=np.float64)

    moment_map: dict[Any, tuple[float, float]] = {}
    for k, d in lead_time.items():
        mv = _moments(d)
        moment_map[k] = mv
        moment_map[str(k)] = mv
    default_mv = next(iter(moment_map.values()))

    mu_vec = np.empty(n_rows, dtype=np.float64)
    var_vec = np.empty(n_rows, dtype=np.float64)
    if len(lead_time_keys) == 1:
        col = lead_time_keys[0]
        for i, val in enumerate(df[col].to_numpy()):
            mv = moment_map.get(val, moment_map.get(str(val), default_mv))
            mu_vec[i] = mv[0]
            var_vec[i] = mv[1]
    else:
        for i, row_vals in enumerate(df[lead_time_keys].itertuples(index=False, name=None)):
            mv = moment_map.get(row_vals, moment_map.get(str(row_vals), default_mv))
            mu_vec[i] = mv[0]
            var_vec[i] = mv[1]
    return mu_vec, var_vec

REGIME_ADAPTIVE_ROUNDING: dict[str, str] = {
    "smooth": "ceil",
    "erratic": "ceil",
    "lumpy": "ceil",
    "intermittent": "round",
}

def _resolve_row_regime_names(df: pd.DataFrame) -> np.ndarray:
    """Return lowercase SBC regime name (`'smooth'`, `'erratic'`, `'intermittent'`, `'lumpy'`) per row."""
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    if "demand_regime_name" in df.columns:
        return (
            df["demand_regime_name"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"nan": "intermittent", "none": "intermittent"})
            .to_numpy(dtype=object)
        )
    if "demand_regime" in df.columns:
        codes = df["demand_regime"].fillna(2).to_numpy(dtype=int)
        return np.array([DEMAND_REGIME_NAMES.get(int(c), "intermittent") for c in codes], dtype=object)
    raise ValueError(
        "Regime-specific inventory policy requires 'demand_regime_name' or 'demand_regime' on the DataFrame."
    )

def _resolve_per_row_service_levels(
    df: pd.DataFrame,
    service_level: float | dict[Any, float] | None,
    default_sl: float = 0.95,
    strict_open_interval: bool = False,
) -> np.ndarray:
    """
    Resolve a 1D float64 vector of target service levels ``alphas`` of length ``len(df)`` from:
    - a per-regime dictionary ``dict[str | int, float]`` (e.g. ``{"smooth": 0.98, "intermittent": 0.85}``),
    - an existing ``df["service_level"]`` column when ``service_level is None``, or
    - a scalar float.
    """
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    n = len(df)
    if isinstance(service_level, dict):
        norm_map: dict[str, float] = {}
        fallback_val = float(service_level.get("default", default_sl))
        for k, v in service_level.items():
            fv = float(v)
            if isinstance(k, (int, np.integer)):
                rname = DEMAND_REGIME_NAMES.get(int(k))
                if rname is None:
                    raise ValueError(f"Unknown demand_regime code {k} in service_level dict.")
                norm_map[rname] = fv
            else:
                ks = str(k).strip().lower()
                if ks != "default" and ks not in DEMAND_REGIME_NAMES.values():
                    raise ValueError(
                        f"Unknown demand regime {k!r} in service_level dict. "
                        f"Expected {list(DEMAND_REGIME_NAMES.values())} or 'default'."
                    )
                norm_map[ks] = fv
        reg_names = _resolve_row_regime_names(df)
        alphas = np.array([norm_map.get(str(r), fallback_val) for r in reg_names], dtype=np.float64)
    elif service_level is None and "service_level" in df.columns:
        alphas = df["service_level"].to_numpy(dtype=np.float64)
    else:
        sl = float(default_sl if service_level is None else service_level)
        alphas = np.full(n, sl, dtype=np.float64)

    if strict_open_interval:
        if np.any((alphas <= 0.0) | (alphas >= 1.0)):
            raise ValueError("'service_level' values must lie strictly between 0 and 1 for King's formula.")
    else:
        if np.any((alphas < 0.0) | (alphas > 1.0)):
            raise ValueError("'service_level' values must lie between 0 and 1.")
    return alphas

def _resolve_per_row_rounding_is_round(
    df: pd.DataFrame,
    rounding: str | dict[Any, str],
    param_name: str = "quantile_rounding",
) -> np.ndarray:
    """
    Return a boolean mask of length ``len(df)`` that is ``True`` where nearest-integer ``"round"``
    is requested and ``False`` where ceiling ``"ceil"`` is requested.

    Supports ``"ceil"``, ``"round"``, ``"regime_adaptive"`` (:data:`REGIME_ADAPTIVE_ROUNDING`),
    or a custom per-regime ``dict[str | int, str]``.
    """
    from opti_stock.time_series import DEMAND_REGIME_NAMES

    n = len(df)
    if isinstance(rounding, str):
        r_norm = rounding.strip().lower()
        if r_norm == "ceil":
            return np.zeros(n, dtype=bool)
        if r_norm == "round":
            return np.ones(n, dtype=bool)
        if r_norm == "regime_adaptive":
            rounding_map = dict(REGIME_ADAPTIVE_ROUNDING)
        else:
            raise ValueError(
                f"Unsupported {param_name} '{rounding}'. Choose from 'ceil', 'round', 'regime_adaptive', or a dict."
            )
    elif isinstance(rounding, dict):
        rounding_map = {}
        for k, v in rounding.items():
            vs = str(v).strip().lower()
            if vs not in ("ceil", "round"):
                raise ValueError(f"Invalid rounding mode {v!r} in {param_name}; expected 'ceil' or 'round'.")
            if isinstance(k, (int, np.integer)):
                rname = DEMAND_REGIME_NAMES.get(int(k))
                if rname is None:
                    raise ValueError(f"Unknown demand_regime code {k} in {param_name}.")
                rounding_map[rname] = vs
            else:
                ks = str(k).strip().lower()
                if ks != "default" and ks not in DEMAND_REGIME_NAMES.values():
                    raise ValueError(f"Unknown demand regime {k!r} in {param_name}.")
                rounding_map[ks] = vs
    else:
        raise TypeError(f"'{param_name}' must be a str or dict.")

    default_mode = rounding_map.get("default", "ceil")
    reg_names = _resolve_row_regime_names(df)
    return np.array([rounding_map.get(str(r), default_mode) == "round" for r in reg_names], dtype=bool)

def _discover_forecast_horizon_cols(
    df: pd.DataFrame,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
) -> list[str]:
    """
    Return horizon-ordered daily point forecast columns ``[h=0, h=1, ..., h=H-1]``.
    """
    if forecast_cols is not None:
        cols = list(forecast_cols)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Forecast columns missing from DataFrame: {missing}")
        if not cols:
            raise ValueError("'forecast_cols' must contain at least one column.")
        return cols

    attached_schema = df.attrs.get("forecast_schema")
    if (
        attached_schema is not None
        and forecast_prefix == "target_t_plus_"
        and forecast_suffix == "_mu"
        and getattr(attached_schema, "target_cols", None)
    ):
        schema_cols = list(attached_schema.mean_cols())
        if schema_cols and all(c in df.columns for c in schema_cols):
            return schema_cols

    parsed: list[tuple[int, str]] = []
    plen = len(forecast_prefix)
    slen = len(forecast_suffix)
    for col in df.columns:
        if not (col.startswith(forecast_prefix) and (slen == 0 or col.endswith(forecast_suffix))):
            continue
        mid = col[plen : len(col) - slen if slen > 0 else len(col)]
        if mid.isdigit():
            parsed.append((int(mid), col))
    if not parsed:
        raise ValueError(
            f"No forecast horizon columns matching '{forecast_prefix}<h>{forecast_suffix}' found on DataFrame."
        )
    parsed.sort(key=lambda pair: pair[0])
    expected_offsets = list(range(len(parsed)))
    actual_offsets = [h for h, _ in parsed]
    if actual_offsets != expected_offsets:
        raise ValueError(
            f"Forecast horizon columns must cover contiguous offsets 0..{len(parsed) - 1}, "
            f"got offsets {actual_offsets}."
        )
    return [col for _, col in parsed]

def _sum_forecast_over_exposure(
    df: pd.DataFrame,
    exposure_mean: np.ndarray,
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
) -> np.ndarray:
    """
    Sum daily point forecasts over each row's expected exposure window ``M_i = E[L_i] + R``:

        CS_i = sum_{h=0}^{floor(M_i) - 1} f_{i, h} + (M_i - floor(M_i)) * f_{i, floor(M_i)}

    When ``M_i`` is an integer, this is the exact ``M_i``-day forecast sum; when ``f_{i, h} = mu_D``
    is constant across horizons, this reduces identically to ``(E[L_i] + R) * mu_D``.
    """
    ordered_cols = _discover_forecast_horizon_cols(
        df,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
    )
    n_rows = len(df)
    n_horizons = len(ordered_cols)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)

    exposure = np.maximum(0.0, np.asarray(exposure_mean, dtype=np.float64))
    exposure = np.where(np.abs(exposure - np.round(exposure)) < 1e-12, np.round(exposure), exposure)
    max_exp = float(np.max(exposure))
    if max_exp > float(n_horizons) + 1e-9:
        raise ValueError(
            f"Forecast horizon H={n_horizons} is shorter than required exposure "
            f"max(E[L] + cycle_time)={max_exp:.4g}."
        )
    exposure = np.minimum(exposure, float(n_horizons))

    fcst_mat = df[ordered_cols].to_numpy(dtype=np.float64)
    fcst_mat = np.maximum(0.0, np.nan_to_num(fcst_mat, nan=0.0, posinf=0.0, neginf=0.0))

    csum = np.empty((n_rows, n_horizons + 1), dtype=np.float64)
    csum[:, 0] = 0.0
    np.cumsum(fcst_mat, axis=1, out=csum[:, 1:])

    m = np.floor(exposure).astype(np.int64)
    frac = exposure - m
    row_idx = np.arange(n_rows, dtype=np.int64)
    cycle_stock = csum[row_idx, m]
    has_frac = frac > 1e-12
    if np.any(has_frac):
        m_safe = np.minimum(m, n_horizons - 1)
        cycle_stock = cycle_stock + np.where(has_frac, frac * fcst_mat[row_idx, m_safe], 0.0)
    return cycle_stock

def _compute_historical_demand_moments(
    out: pd.DataFrame,
    history: pd.DataFrame | None,
    ts_id_cols: list[str] | None,
    period_col: str,
    var_col: str,
    window: int,
    method_norm: str,
    missing_history_hint: str = "",
    seasonal_period: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute or retrieve cached causal historical daily demand moments ``(mu_d, std_d)``
    over the trailing ``window`` periods (``method_norm="trailing"``) or trailing
    ``max(2, window // seasonal_period)`` same-cycle observations (``method_norm="seasonal"``).
    """
    sp = max(1, int(seasonal_period))
    cache_suffix = f"_{sp}" if (method_norm == "seasonal" and sp != 7) else ""
    mu_cache_col = f"_kings_mu_d_{method_norm}_{int(window)}{cache_suffix}"
    std_cache_col = f"_kings_std_d_{method_norm}_{int(window)}{cache_suffix}"
    if mu_cache_col in out.columns and std_cache_col in out.columns:
        return (
            out[mu_cache_col].to_numpy(dtype=np.float64),
            out[std_cache_col].to_numpy(dtype=np.float64),
        )

    if history is None:
        suffix = f" {missing_history_hint}".rstrip()
        raise ValueError(f"'history' DataFrame is required when method='{method_norm}'.{suffix}")
    id_cols = list(ts_id_cols) if ts_id_cols else [
        c for c in ("store_id", "item_id") if c in out.columns and c in history.columns
    ]
    if not id_cols:
        id_cols = [c for c in ("id", "item_id") if c in out.columns and c in history.columns]
    if not id_cols:
        raise ValueError("Could not infer 'ts_id_cols' shared between 'df' and 'history'.")

    dense_hist = DenseHistory.from_frame(history, id_cols, period_col, var_col)
    r, c = dense_hist.locate(out)
    hist_mat = dense_hist.matrix
    if method_norm == "seasonal":
        n_seasons = max(2, int(window) // sp)
        offsets = -sp * np.arange(1, n_seasons + 1)
    else:
        offsets = np.arange(-max(2, int(window)), 0)

    idx = c[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < hist_mat.shape[1]) & (r[:, None] >= 0) & (c[:, None] >= 0)
    vals = np.where(
        valid,
        hist_mat[np.clip(r, 0, None)[:, None], np.clip(idx, 0, hist_mat.shape[1] - 1)],
        np.nan,
    )
    n_valid = np.sum(np.isfinite(vals), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu_d = np.where(n_valid > 0, np.nanmean(vals, axis=1), 0.0)
        std_d = np.where(n_valid > 1, np.nanstd(vals, axis=1, ddof=1), 0.0)
    mu_d = np.nan_to_num(mu_d, nan=0.0, posinf=0.0, neginf=0.0)
    std_d = np.nan_to_num(std_d, nan=0.0, posinf=0.0, neginf=0.0)
    return mu_d, std_d

def compute_kings_target_inventory(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    service_level: float | dict[Any, float] = 0.95,
    history: pd.DataFrame | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    window: int = 56,
    method: str = "trailing",
    rounding: str | dict[Any, str] = "round",
    target_col: str = "target_inventory",
    dist_col: str = "demand_distribution",
    seasonal_period: int | None = None,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Computes order-up-to target inventory ``S_t`` using **King's Formula** (Normal approximation
    for demand during stochastic lead time + review period):

        mu_DDLT    = (E[L] + R) * mu_D
        sigma_King = sqrt((E[L] + R) * sigma_D^2 + Var(L) * mu_D^2)
        SS_King    = Phi^{-1}(alpha) * sigma_King
        S_King     = round_or_ceil(max(0, mu_DDLT + SS_King))

    Parameters
    ----------
    df : pd.DataFrame
        Decision rows (one row per SKU and decision period ``period_col``).
    lead_time : DiscreteDistribution | dict | int
        Replenishment lead-time distribution(s) or deterministic integer lead time.
    lead_time_keys : list[str], optional
        Columns mapping each row to its lead-time distribution when ``lead_time`` is a dict.
    cycle_time : int, default 1
        Review period ``R`` in periods.
    service_level : float, default 0.95
        Target cycle service level (instock quantile ``alpha in (0, 1)``).
    history : pd.DataFrame, optional
        Long historical demand panel ``(ts_id_cols, period_col, var_col)`` required when
        ``method in ("trailing", "seasonal")``.
    ts_id_cols : list[str], optional
        Series identifier columns (inferred from ``df`` if omitted).
    period_col, var_col : str
        Period and demand column names in ``history``.
    window : int, default 56
        Trailing historical window length in periods for ``method="trailing"`` (or
        ``window // seasonal_period`` seasonal cycles for ``method="seasonal"``).
    method : {"trailing", "seasonal", "model"}, default "trailing"
        How per-period demand mean ``mu_D`` and standard deviation ``sigma_D`` are estimated:
        - ``"trailing"``: sample mean and sample std (``ddof=1``) over the trailing ``window``
          periods ``[t - window, t)`` strictly before decision period ``t``.
        - ``"seasonal"``: sample mean and sample std over the last ``max(2, window // seasonal_period)``
          same-season observations strictly before decision period ``t``.
        - ``"model"``: uses the forecaster's predicted distribution moments on ``df`` (from
          ``dist_col`` if present, or from ``target_t_plus_<h>_mu`` and trailing ``sigma_D``)
          combined with Gaussian quantile ``Phi^{-1}(alpha)``.
    rounding : {"round", "ceil"}, default "round"
        Whether to round continuous ``mu_DDLT + z_alpha * sigma_King`` to nearest integer
        (``"round"``) or round up (``"ceil"``).
    target_col : str, default "target_inventory"
        Output column name written to the returned DataFrame copy.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``target_col``, ``kings_cycle_stock``, ``kings_safety_stock``,
        and ``kings_sigma`` columns populated.
    """
    method_norm = method.lower().strip()
    if method_norm not in ("trailing", "seasonal", "model"):
        raise ValueError(f"Unsupported King's formula method '{method}'. Choose from 'trailing', 'seasonal', 'model'.")

    out = df.copy()
    alphas = _resolve_per_row_service_levels(out, service_level, default_sl=0.95, strict_open_interval=True)
    is_cont_round = isinstance(rounding, str) and rounding.strip().lower() in ("none", "exact", "continuous")
    use_round_mask = (
        np.zeros(len(out), dtype=bool)
        if is_cont_round
        else _resolve_per_row_rounding_is_round(out, rounding, param_name="rounding")
    )
    mu_lt, var_lt = _lead_time_mean_var_vectors(out, lead_time, lead_time_keys)
    exposure_mean = mu_lt + float(cycle_time)
    z_alpha = norm.ppf(alphas)

    if method_norm == "model" and dist_col in out.columns and out[dist_col].notna().all():
        distrs = list(out[dist_col])
        mu_ddlt = np.array([float(d.mean()) for d in distrs], dtype=np.float64)
        sigma_king = np.array([float(d.std()) for d in distrs], dtype=np.float64)
    else:
        hist_method = "trailing" if method_norm == "model" else method_norm
        eff_sp = int(seasonal_period) if seasonal_period is not None else parse_time_granularity(freq).primary_seasonal_period
        mu_d, std_d = _compute_historical_demand_moments(
            out=out,
            history=history,
            ts_id_cols=ts_id_cols,
            period_col=period_col,
            var_col=var_col,
            window=window,
            method_norm=hist_method,
            missing_history_hint=f"(and '{dist_col}' is absent)" if method_norm == "model" else "",
            seasonal_period=eff_sp,
        )
        if method_norm == "model":
            try:
                mu_cols = _discover_forecast_horizon_cols(out)
            except ValueError:
                mu_cols = []
            if mu_cols:
                mu_d = np.nanmean(out[mu_cols].to_numpy(dtype=np.float64), axis=1)
                mu_d = np.nan_to_num(mu_d, nan=0.0, posinf=0.0, neginf=0.0)

        mu_ddlt = exposure_mean * mu_d
        sigma_king = np.sqrt(np.maximum(0.0, exposure_mean * (std_d ** 2) + var_lt * (mu_d ** 2)))

    safety_stock = z_alpha * sigma_king
    raw_target = np.maximum(0.0, mu_ddlt + safety_stock)
    if is_cont_round:
        target_inv = raw_target.astype(np.float64)
    elif np.all(use_round_mask):
        target_inv = np.round(raw_target).astype(np.int64)
    elif not np.any(use_round_mask):
        target_inv = np.ceil(raw_target).astype(np.int64)
    else:
        target_inv = np.where(use_round_mask, np.round(raw_target), np.ceil(raw_target)).astype(np.int64)

    out["kings_cycle_stock"] = mu_ddlt
    out["kings_safety_stock"] = safety_stock
    out["kings_sigma"] = sigma_king
    out[target_col] = target_inv
    return out

def compute_forecast_kings_target_inventory(
    df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int = 1,
    lead_time_keys: list[str] | None = None,
    cycle_time: int = 1,
    service_level: float | dict[Any, float] = 0.95,
    history: pd.DataFrame | None = None,
    ts_id_cols: list[str] | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    window: int = 56,
    kings_method: str = "trailing",
    rounding: str | dict[Any, str] = "round",
    forecast_cols: list[str] | tuple[str, ...] | None = None,
    forecast_prefix: str = "target_t_plus_",
    forecast_suffix: str = "_mu",
    target_col: str = "target_inventory",
    seasonal_period: int | None = None,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Computes hybrid order-up-to target inventory ``S_t`` combining a **forward-looking ML/GLM
    forecast cycle stock** over the next ``M = E[L] + R`` days with **King's Formula safety stock**:

        M          = E[L] + R
        CS_fcst    = sum_{h=0}^{floor(M)-1} hat_mu_{t+h} + (M - floor(M)) * hat_mu_{t+floor(M)}
        sigma_King = sqrt((E[L] + R) * sigma_D^2 + Var(L) * mu_D^2)
        SS_King    = Phi^{-1}(alpha) * sigma_King
        S_hybrid   = round_or_ceil(max(0, CS_fcst + SS_King))

    Why this policy is useful
    -------------------------
    Isolates the operational benefit of replacing backward-looking trailing average cycle stock
    ``(E[L] + R) * mu_D`` with covariate-aware multi-horizon forecasts (capturing upcoming day-of-week,
    price, SNAP, and holiday effects over ``E[L] + R`` days) while keeping the classical Gaussian
    King's safety-stock buffer unchanged. Comparing Pure King's vs. ``forecast_kings`` vs. exact
    ``DDLT`` convolution cleanly separates **point-forecast cycle-stock value** from **non-Gaussian
    distributional convolution safety-stock value**.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``target_col``, ``forecast_cycle_stock``, ``kings_safety_stock``,
        and ``kings_sigma`` columns populated.
    """
    method_norm = kings_method.lower().strip()
    if method_norm not in ("trailing", "seasonal"):
        raise ValueError(
            f"Unsupported kings_method '{kings_method}' for forecast_kings. Choose from 'trailing' or 'seasonal'."
        )

    out = df.copy()
    alphas = _resolve_per_row_service_levels(out, service_level, default_sl=0.95, strict_open_interval=True)
    is_cont_round = isinstance(rounding, str) and rounding.strip().lower() in ("none", "exact", "continuous")
    use_round_mask = (
        np.zeros(len(out), dtype=bool)
        if is_cont_round
        else _resolve_per_row_rounding_is_round(out, rounding, param_name="rounding")
    )
    mu_lt, var_lt = _lead_time_mean_var_vectors(out, lead_time, lead_time_keys)
    exposure_mean = mu_lt + float(cycle_time)
    z_alpha = norm.ppf(alphas)

    cycle_stock = _sum_forecast_over_exposure(
        out,
        exposure_mean=exposure_mean,
        forecast_cols=forecast_cols,
        forecast_prefix=forecast_prefix,
        forecast_suffix=forecast_suffix,
    )
    eff_sp = int(seasonal_period) if seasonal_period is not None else parse_time_granularity(freq).primary_seasonal_period
    mu_d, std_d = _compute_historical_demand_moments(
        out=out,
        history=history,
        ts_id_cols=ts_id_cols,
        period_col=period_col,
        var_col=var_col,
        window=window,
        method_norm=method_norm,
        seasonal_period=eff_sp,
    )
    sigma_king = np.sqrt(np.maximum(0.0, exposure_mean * (std_d ** 2) + var_lt * (mu_d ** 2)))
    safety_stock = z_alpha * sigma_king
    raw_target = np.maximum(0.0, cycle_stock + safety_stock)

    if is_cont_round:
        target_inv = raw_target.astype(np.float64)
    elif np.all(use_round_mask):
        target_inv = np.round(raw_target).astype(np.int64)
    elif not np.any(use_round_mask):
        target_inv = np.ceil(raw_target).astype(np.int64)
    else:
        target_inv = np.where(use_round_mask, np.round(raw_target), np.ceil(raw_target)).astype(np.int64)

    out["forecast_cycle_stock"] = cycle_stock
    out["kings_safety_stock"] = safety_stock
    out["kings_sigma"] = sigma_king
    out[target_col] = target_inv
    return out
