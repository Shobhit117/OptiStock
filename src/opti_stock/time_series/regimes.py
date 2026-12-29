"""Syntetos-Boylan-Croston (SBC) demand regime classification."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from opti_stock.time_granularity import TimeGranularity, parse_time_granularity


SBC_ADI_THRESHOLD: float = 1.32

SBC_CV2_THRESHOLD: float = 0.49

DEMAND_REGIME_NAMES: dict[int, str] = {
    0: "smooth",
    1: "erratic",
    2: "intermittent",
    3: "lumpy",
}

DEMAND_REGIME_CODES: dict[str, int] = {v: k for k, v in DEMAND_REGIME_NAMES.items()}

def _aggregate_subdaily_to_daily(
    work: pd.DataFrame,
    id_cols: list[str],
    period_col: str,
    var_col: str,
    gran: TimeGranularity,
) -> pd.DataFrame:
    """Aggregate sub-daily ``work`` rows into daily buckets per series for SBC regime classification."""
    p_ser = work[period_col]
    if isinstance(p_ser.dtype, pd.CategoricalDtype):
        p_ser = p_ser.astype(p_ser.cat.categories.dtype)
    if pd.api.types.is_datetime64_any_dtype(p_ser.dtype):
        day_key = pd.DatetimeIndex(p_ser).normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
    else:
        p_num = pd.to_numeric(p_ser, errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        p0 = int(p_num.min()) if len(p_num) else 0
        day_key = (p_num - p0) // gran.steps_per_day_int
    daily = work[id_cols].copy()
    daily["_day_key"] = day_key
    daily[var_col] = work[var_col].fillna(0.0).to_numpy(dtype=np.float64)
    out = daily.groupby([*id_cols, "_day_key"], observed=True, as_index=False)[var_col].sum()
    out = out.rename(columns={"_day_key": period_col}).sort_values(by=[*id_cols, period_col])
    return out

def classify_demand_regimes(
    df: pd.DataFrame,
    ts_id_cols: list[str] | tuple[str, ...],
    period_col: str = "day",
    var_col: str = "demand",
    adi_threshold: float = SBC_ADI_THRESHOLD,
    cv2_threshold: float = SBC_CV2_THRESHOLD,
    train_end_period: Any = None,
    freq: str | TimeGranularity = "D",
) -> pd.DataFrame:
    """
    Classify each series into Syntetos-Boylan-Croston (SBC) demand categories (`smooth`,
    `erratic`, `intermittent`, `lumpy`) strictly on post-first-sale training observations.

    Following Long et al. (2023, Eq. 1) and Syntetos, Boylan & Croston (2005):
    - ``ADI = Days available since first sale / Days with sale`` (cutoff ``1.32``)
    - ``CV^2 = Var(Y | Y > 0) / E[Y | Y > 0]^2`` (cutoff ``0.49``)

    Pre-launch leading zeros prior to a series' first positive sale are excluded from
    ``Days available since first sale`` so newly launched fast-moving SKUs are not
    misclassified as intermittent or lumpy. Series with at most 1 positive sale over a
    multi-period panel (`n_total_periods > 7` and `n_pos <= 1`) are assigned to
    ``intermittent`` (`demand_regime = 2`) since a single observation cannot establish
    smooth demand.

    Returns
    -------
    pd.DataFrame
        One row per unique ``ts_id_cols`` with columns ``[*ts_id_cols, "periods_available",
        "periods_with_sale", "days_available", "days_with_sale", "adi", "cv2", "zero_rate",
        "overdispersion", "positive_overdispersion", "velocity_tier", "demand_regime",
        "demand_regime_name"]``.
    """
    gran = parse_time_granularity(freq)
    id_cols = list(ts_id_cols)
    work = df[id_cols + [period_col, var_col]].copy()
    if train_end_period is not None:
        work = work[work[period_col] <= train_end_period].copy()
    work = work.sort_values(by=id_cols + [period_col])

    # Native-period post-first-sale dispersion (governs Poisson vs. NB2 at the forecasted tick level):
    vals = work[var_col].fillna(0.0).to_numpy(dtype=np.float64)
    is_pos = (vals > 0.0).astype(np.int64)
    group_keys = [work[c] for c in id_cols]

    cum_pos = pd.Series(is_pos, index=work.index).groupby(group_keys, observed=True).cumsum().to_numpy()
    has_any_pos = (
        pd.Series(is_pos, index=work.index).groupby(group_keys, observed=True).transform("max").to_numpy() > 0
    )
    in_active_window = (cum_pos > 0) | (~has_any_pos)

    work["_active_val"] = np.where(in_active_window, vals, np.nan)
    work["_pos_val"] = np.where(vals > 0.0, vals, np.nan)

    grp = work.groupby(id_cols, observed=True, as_index=False)
    agg = grp.agg(
        n_total_periods=(var_col, "count"),
        periods_available=("_active_val", "count"),
        active_mean=("_active_val", "mean"),
        active_var=("_active_val", "var"),
        periods_with_sale=("_pos_val", "count"),
        pos_mean=("_pos_val", "mean"),
        pos_var=("_pos_val", "var"),
    )

    nat_periods_avail = agg["periods_available"].to_numpy(dtype=np.int64)
    nat_periods_sale = agg["periods_with_sale"].to_numpy(dtype=np.int64)
    act_mean = agg["active_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    act_var = agg["active_var"].fillna(0.0).to_numpy(dtype=np.float64)
    nat_p_mean = agg["pos_mean"].fillna(0.0).to_numpy(dtype=np.float64)
    nat_p_var = agg["pos_var"].fillna(0.0).to_numpy(dtype=np.float64)

    # For sub-daily panels, evaluate SBC ADI / CV^2 on daily-aggregated totals so overnight zeros
    # do not push smooth daily sellers past the daily-calibrated ADI=1.32 cutoff:
    if gran.is_subdaily and len(work) > 0:
        d_work = _aggregate_subdaily_to_daily(work, id_cols, period_col, var_col, gran)
        d_vals = d_work[var_col].to_numpy(dtype=np.float64)
        d_pos = (d_vals > 0.0).astype(np.int64)
        d_gkeys = [d_work[c] for c in id_cols]
        d_cum = pd.Series(d_pos, index=d_work.index).groupby(d_gkeys, observed=True).cumsum().to_numpy()
        d_any = pd.Series(d_pos, index=d_work.index).groupby(d_gkeys, observed=True).transform("max").to_numpy() > 0
        d_work["_active_val"] = np.where((d_cum > 0) | (~d_any), d_vals, np.nan)
        d_work["_pos_val"] = np.where(d_vals > 0.0, d_vals, np.nan)
        sbc_agg = d_work.groupby(id_cols, observed=True, as_index=False).agg(
            n_total_periods=(var_col, "count"),
            days_available=("_active_val", "count"),
            days_with_sale=("_pos_val", "count"),
            pos_mean=("_pos_val", "mean"),
            pos_var=("_pos_val", "var"),
        )
        sbc_agg = agg[id_cols].merge(sbc_agg, on=id_cols, how="left")
        sbc_avail = sbc_agg["days_available"].fillna(0).to_numpy(dtype=np.float64)
        sbc_sale = sbc_agg["days_with_sale"].fillna(0).to_numpy(dtype=np.float64)
        n_tot = sbc_agg["n_total_periods"].fillna(0).to_numpy(dtype=np.float64)
        p_mean = sbc_agg["pos_mean"].fillna(0.0).to_numpy(dtype=np.float64)
        p_var = sbc_agg["pos_var"].fillna(0.0).to_numpy(dtype=np.float64)
    else:
        sbc_avail = nat_periods_avail.astype(np.float64)
        sbc_sale = nat_periods_sale.astype(np.float64)
        n_tot = agg["n_total_periods"].to_numpy(dtype=np.float64)
        p_mean = nat_p_mean
        p_var = nat_p_var

    with np.errstate(divide="ignore", invalid="ignore"):
        adi = np.where(sbc_sale > 0.0, sbc_avail / sbc_sale, np.inf)
        p_pos = np.where(sbc_avail > 0.0, sbc_sale / sbc_avail, 0.0)
        cv2 = np.where(p_mean > 1e-12, p_var / (p_mean * p_mean), 0.0)

    # Guard single-sale or ultra-short (~1-week active window in multi-week panels) series from
    # appearing artificially "smooth", scaling day-calibrated cutoffs (7d / 14d) on super-daily panels:
    if gran.is_superdaily:
        min_active_periods = max(2.0, float(math.ceil(7.0 * gran.periods_per_day)))
        min_panel_periods = max(4.0, float(math.ceil(14.0 * gran.periods_per_day)))
    else:
        min_active_periods = 7.0
        min_panel_periods = 14.0

    sparse_short_history = (
        ((sbc_sale <= 1.0) & (n_tot > min_active_periods))
        | ((sbc_avail < min_active_periods) & (n_tot > min_panel_periods))
    )
    p_pos_eff = np.where(sparse_short_history, np.minimum(p_pos, sbc_sale / np.maximum(n_tot, 1.0)), p_pos)
    adi_eff = np.where(
        sparse_short_history & (sbc_sale > 0.0),
        np.maximum(adi, n_tot / np.maximum(sbc_sale, 1.0)),
        adi,
    )

    is_intermittent = adi_eff >= float(adi_threshold)
    is_erratic = cv2 >= float(cv2_threshold)
    regime_code = (is_intermittent.astype(int) * 2 + is_erratic.astype(int)).astype(int)
    vel_tier = np.where(p_pos_eff >= 0.75, 2, np.where(p_pos_eff >= 0.25, 1, 0)).astype(int)

    out = agg[id_cols].copy()
    out["periods_available"] = nat_periods_avail.astype(int)
    out["periods_with_sale"] = nat_periods_sale.astype(int)
    out["days_available"] = sbc_avail.astype(int)
    out["days_with_sale"] = sbc_sale.astype(int)
    out["adi"] = adi_eff
    out["cv2"] = cv2
    out["zero_rate"] = np.clip(1.0 - p_pos_eff, 0.0, 1.0)
    out["overdispersion"] = (act_var > act_mean).astype(int)
    out["positive_overdispersion"] = (nat_p_var > nat_p_mean).astype(int)
    out["velocity_tier"] = vel_tier
    out["demand_regime"] = regime_code
    out["demand_regime_name"] = pd.Series(regime_code, index=out.index).map(DEMAND_REGIME_NAMES).astype("category")
    return out
