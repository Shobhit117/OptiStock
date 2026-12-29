"""Causal reference budget calculation, summary, and validation helpers."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.economics.scenarios import UNCONSTRAINED_BUDGET_SENTINEL


def _resolve_expected_lead_times(
    items_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float,
    lead_time_keys: list[str] | None = None,
) -> np.ndarray:
    """Compute per-item expected lead time ``E[L_i]`` for causal reference budget calibration."""
    n = len(items_df)
    if isinstance(lead_time, (int, float, np.integer, np.floating)):
        return np.full(n, max(0.0, float(lead_time)), dtype=np.float64)

    def _dist_mean(d: DiscreteDistribution) -> float:
        sup = d.min + np.arange(len(d.pmf), dtype=np.float64) * d.bin_size
        return float(np.dot(sup, d.pmf))

    if isinstance(lead_time, DiscreteDistribution) or not lead_time_keys:
        d = lead_time if isinstance(lead_time, DiscreteDistribution) else next(iter(lead_time.values()))
        return np.full(n, _dist_mean(d), dtype=np.float64)

    valid_keys = [k for k in lead_time_keys if k in items_df.columns]
    if not valid_keys:
        d = next(iter(lead_time.values()))
        return np.full(n, _dist_mean(d), dtype=np.float64)

    mean_map: dict[Any, float] = {}
    for k, d in lead_time.items():
        m = _dist_mean(d)
        mean_map[k] = m
        mean_map[str(k)] = m
    fallback = next(iter(mean_map.values()))

    out = np.empty(n, dtype=np.float64)
    if len(valid_keys) == 1:
        for idx, val in enumerate(items_df[valid_keys[0]].to_numpy()):
            out[idx] = mean_map.get(val, mean_map.get(str(val), fallback))
    else:
        for idx, row_vals in enumerate(items_df[valid_keys].itertuples(index=False, name=None)):
            out[idx] = mean_map.get(row_vals, mean_map.get(str(row_vals), fallback))
    return out

def _slice_trailing_budget_window(
    df: pd.DataFrame,
    period_col: str,
    budget_window: int,
) -> pd.DataFrame:
    """Return rows in the trailing `max(2, budget_window)` periods for integer or timestamp `period_col`."""
    win = max(2, int(budget_window))
    p_ser = df[period_col]
    if pd.api.types.is_integer_dtype(p_ser.dtype):
        min_period = int(p_ser.max()) - win + 1
    else:
        uniq_p = np.sort(p_ser.dropna().unique())
        min_period = uniq_p[max(0, len(uniq_p) - win)]
    return df[p_ser >= min_period]

def _filter_up_to_period(df: pd.DataFrame, period_col: str, cutoff: Any) -> pd.DataFrame:
    """Filter `df[period_col] <= cutoff` safely across integer, datetime64, and general ordered period types."""
    col = df[period_col]
    if pd.api.types.is_datetime64_any_dtype(col.dtype):
        cutoff_val = pd.Timestamp(cutoff)
    elif pd.api.types.is_integer_dtype(col.dtype) and not isinstance(cutoff, pd.Timestamp):
        cutoff_val = int(cutoff)
    else:
        cutoff_val = cutoff
    return df[col <= cutoff_val]

def _compute_causal_reference_budgets(
    sales_train_df: pd.DataFrame,
    sku_econ_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float,
    lead_time_keys: list[str] | None,
    cycle_time: int,
    budget_window: int,
    budget_tightness_grid: tuple[float, ...] | list[float],
    period_col: str = "day",
    var_col: str = "demand",
) -> pd.DataFrame:
    """
    Calibrate model-independent store reference budgets ``B_ref`` strictly on trailing training demand.

    For each ``(store_id, item_id)``, computes rolling ``M_i = max(1, round(E[L_i] + R))``-period
    exposure demand sums over the last ``budget_window`` training periods, evaluates the empirical
    quantile at the item's unconstrained critical fractile ``alpha_i(0)``, and sums
    ``purchase_cost * q_ref`` per store.
    """
    recent = _slice_trailing_budget_window(sales_train_df, period_col, budget_window)[
        ["store_id", "item_id", period_col, var_col]
    ].copy()

    econ_work = sku_econ_df.copy().reset_index(drop=True)
    exp_lt = _resolve_expected_lead_times(econ_work, lead_time=lead_time, lead_time_keys=lead_time_keys)
    exposure_periods = np.maximum(1, np.rint(exp_lt + float(cycle_time)).astype(np.int64))
    econ_work["_exposure_periods"] = exposure_periods

    periods_sorted = np.sort(recent[period_col].unique())
    n_periods = len(periods_sorted)
    period_to_col = pd.Series(np.arange(n_periods, dtype=np.int64), index=periods_sorted)

    item_keys = econ_work[["store_id", "item_id"]].copy()
    item_keys["_row_idx"] = np.arange(len(econ_work), dtype=np.int64)
    merged = recent.merge(item_keys, on=["store_id", "item_id"], how="inner")

    dem_mat = np.zeros((len(econ_work), n_periods), dtype=np.float64)
    if not merged.empty and n_periods > 0:
        r_idx = merged["_row_idx"].to_numpy(dtype=np.int64)
        c_idx = period_to_col.reindex(merged[period_col]).to_numpy(dtype=np.int64)
        vals = np.maximum(0.0, merged[var_col].fillna(0.0).to_numpy(dtype=np.float64))
        dem_mat[r_idx, c_idx] = vals

    csum = np.zeros((len(econ_work), n_periods + 1), dtype=np.float64)
    np.cumsum(dem_mat, axis=1, out=csum[:, 1:])

    alphas = np.clip(econ_work["unconstrained_crit_fractile"].to_numpy(dtype=np.float64), 0.0, 1.0)
    q_ref = np.zeros(len(econ_work), dtype=np.int64)

    for m_len in np.unique(exposure_periods):
        mask = exposure_periods == m_len
        idx_rows = np.flatnonzero(mask)
        eff_m = int(min(int(m_len), max(1, n_periods)))
        # Rolling eff_m-period sums across trailing training window: shape (len(idx_rows), n_windows)
        win_sums = csum[idx_rows, eff_m:] - csum[idx_rows, :-eff_m]
        if int(m_len) > eff_m and eff_m > 0:
            win_sums = win_sums * (float(m_len) / float(eff_m))
        win_sorted = np.sort(win_sums, axis=1)
        n_win = win_sorted.shape[1]
        # Ceiling order-statistic index matching DiscreteDistribution.quantile(alpha)
        k_pos = np.clip(np.ceil(alphas[idx_rows] * n_win).astype(np.int64) - 1, 0, max(0, n_win - 1))
        q_vals = np.ceil(win_sorted[np.arange(len(idx_rows)), k_pos]).astype(np.int64)
        q_ref[idx_rows] = np.maximum(0, q_vals)

    econ_work["ref_target_units"] = q_ref
    econ_work["ref_target_spend"] = econ_work["purchase_cost"].to_numpy(dtype=np.float64) * q_ref
    econ_work["ref_cycle_cogs"] = (
        econ_work["purchase_cost"].to_numpy(dtype=np.float64)
        * econ_work["train_mean_demand"].to_numpy(dtype=np.float64)
        * (exp_lt + float(cycle_time))
    )

    budget_rows: list[dict[str, Any]] = []
    for store_id, grp in econ_work.groupby("store_id", observed=True):
        ref_budget = float(grp["ref_target_spend"].sum())
        cycle_cogs = float(grp["ref_cycle_cogs"].sum())
        n_skus = int(len(grp))
        ref_units = int(grp["ref_target_units"].sum())
        for beta in budget_tightness_grid:
            beta_f = float(beta)
            is_unconstrained = bool(np.isinf(beta_f))
            b_amt = float(UNCONSTRAINED_BUDGET_SENTINEL) if is_unconstrained else round(beta_f * ref_budget, 2)
            label = "unconstrained" if is_unconstrained else f"tightness_{int(round(beta_f * 100)):02d}pct"
            budget_rows.append(
                {
                    "store_id": str(store_id),
                    "economic_scenario": str(grp["economic_scenario"].iloc[0]),
                    "econ_seed": int(grp["econ_seed"].iloc[0]),
                    "budget_regime": label,
                    "budget_tightness": beta_f,
                    "is_unconstrained": is_unconstrained,
                    "budget_amount": b_amt,
                    "reference_budget": round(ref_budget, 2),
                    "expected_cycle_cogs": round(cycle_cogs, 2),
                    "n_skus": n_skus,
                    "reference_total_units": ref_units,
                }
            )
    return pd.DataFrame(budget_rows)

def summarize_economic_scenario(sku_econ_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a diagnostic summary table of unit economics overall, by ``cat_id``, and by ``demand_regime_name``.
    """
    slices: list[tuple[str, str, pd.DataFrame]] = [("overall", "ALL", sku_econ_df)]
    if "cat_id" in sku_econ_df.columns:
        for cat, g in sku_econ_df.groupby("cat_id", observed=True):
            slices.append(("cat_id", str(cat), g))
    if "demand_regime_name" in sku_econ_df.columns:
        for reg, g in sku_econ_df.groupby("demand_regime_name", observed=True):
            slices.append(("demand_regime", str(reg), g))

    rows: list[dict[str, Any]] = []
    for group_type, group_val, g in slices:
        if g.empty:
            continue
        cf = g["unconstrained_crit_fractile"].to_numpy(dtype=np.float64)
        p_rate_col = "period_holding_rate" if "period_holding_rate" in g.columns else "daily_holding_rate"
        row_dict: dict[str, Any] = {
            "economic_scenario": str(g["economic_scenario"].iloc[0]),
            "econ_seed": int(g["econ_seed"].iloc[0]),
            "group_type": group_type,
            "group_value": group_val,
            "n_sku_stores": int(len(g)),
            "sell_price_ref_median": round(float(g["sell_price_ref"].median()), 3),
            "purchase_cost_median": round(float(g["purchase_cost"].median()), 3),
            "gross_margin_mean": round(float(g["gross_margin_ref"].mean()), 4),
            "gross_margin_std": round(float(g["gross_margin_ref"].std(ddof=0)), 4),
            "period_holding_rate_mean": round(float(g[p_rate_col].mean()), 6),
            "daily_holding_rate_mean": round(float(g["daily_holding_rate"].mean()), 4),
            "unit_holding_cost_mean": round(float(g["unit_holding_cost"].mean()), 4),
            "shortage_penalty_mean": round(float(g["shortage_penalty"].mean()), 4),
            "crit_fractile_min": round(float(np.min(cf)), 4),
            "crit_fractile_p05": round(float(np.quantile(cf, 0.05)), 4),
            "crit_fractile_median": round(float(np.median(cf)), 4),
            "crit_fractile_mean": round(float(np.mean(cf)), 4),
            "crit_fractile_p95": round(float(np.quantile(cf, 0.95)), 4),
            "crit_fractile_max": round(float(np.max(cf)), 4),
        }
        if "shelf_life_periods" in g.columns:
            sl_p = g["shelf_life_periods"].to_numpy(dtype=np.int64)
            per_mask = sl_p > 0
            row_dict["perishable_sku_fraction"] = round(float(np.mean(per_mask)), 4)
            row_dict["perishable_shelf_life_median"] = (
                round(float(np.median(sl_p[per_mask])), 2) if np.any(per_mask) else 0.0
            )
        rows.append(row_dict)
    return pd.DataFrame(rows)

def validate_economic_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """
    Validate that an economic or decision DataFrame satisfies all solver and simulator invariants.

    Checks
    ------
    1. Required columns present (`sell_price` or `sell_price_ref`, `purchase_cost`, `shortage_penalty`, `salvage_value`).
    2. Strictly positive `sell_price` and `purchase_cost`.
    3. Non-negative `shortage_penalty` and `unit_holding_cost` (if present).
    4. Strict inequality ``0 <= salvage_value < purchase_cost`` required by :func:`solve_multi_product_newsvendor`.
    5. Positive critical-fractile denominator ``sell_price - salvage_value + shortage_penalty > 0``.
    """
    price_col = "sell_price" if "sell_price" in df.columns else "sell_price_ref"
    required = [price_col, "purchase_cost", "shortage_penalty", "salvage_value"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required economic columns: {missing}")

    p = df[price_col].to_numpy(dtype=np.float64)
    c = df["purchase_cost"].to_numpy(dtype=np.float64)
    b = df["shortage_penalty"].to_numpy(dtype=np.float64)
    v = df["salvage_value"].to_numpy(dtype=np.float64)

    if np.any(~np.isfinite(p)) or np.any(p <= 0.0):
        raise ValueError(f"Column '{price_col}' must be finite and strictly positive.")
    if np.any(~np.isfinite(c)) or np.any(c <= 0.0):
        raise ValueError("Column 'purchase_cost' must be finite and strictly positive.")
    if np.any(~np.isfinite(b)) or np.any(b < 0.0):
        raise ValueError("Column 'shortage_penalty' must be finite and non-negative.")
    if np.any(~np.isfinite(v)) or np.any(v >= c):
        raise ValueError("Column 'salvage_value' must be finite and strictly less than 'purchase_cost' on every row.")

    denom = p - v + b
    if np.any(denom <= 0.0):
        raise ValueError("Critical fractile denominator (sell_price - salvage_value + shortage_penalty) must be > 0.")

    if "unit_holding_cost" in df.columns:
        h = df["unit_holding_cost"].to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(h)) or np.any(h < 0.0):
            raise ValueError("Column 'unit_holding_cost' must be finite and non-negative.")

    loss_leader_frac = float(np.mean(p < c))
    return {
        "n_rows": int(len(df)),
        "valid": True,
        "loss_leader_row_fraction": round(loss_leader_frac, 6),
        "min_sell_price": float(np.min(p)),
        "min_purchase_cost": float(np.min(c)),
        "max_salvage_to_cost_ratio": float(np.max(v / c)),
    }
