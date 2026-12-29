"""Simulation KPI aggregation (`compute_simulation_kpis`) and `InventorySimulationResult`."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def compute_simulation_kpis(
    trajectory_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    item_id_cols: list[str] | None = None,
    period_col: str = "day",
) -> pd.DataFrame:
    """
    Aggregates operational and economic inventory simulation KPIs overall or by `group_cols`.

    KPI Definitions
    ---------------
    - `fill_rate`: `total_sold / total_demand` (proportion of unit demand fulfilled immediately; `1.0` if `total_demand == 0`).
    - `stockout_frequency`: fraction of item-periods with `lost_sales > 0`.
    - `cycle_service_level`: `1.0 - stockout_frequency` (fraction of item-periods with zero stockout).
    - `avg_closing_inv`: mean closing on-hand inventory per item-period.
    - `avg_on_hand`: mean on-hand inventory after shipment arrivals and before demand.
    - `avg_in_transit`: mean in-transit pipeline inventory at end of period.
    - `inventory_turnover`: `total_sold / avg_closing_inv`.
    - Financial KPIs (included automatically when price/cost columns exist):
      `total_revenue`, `total_purchase_cost`, `total_holding_cost`, `total_shortage_cost`,
      `total_profit`, and `profit_margin_pct` (`100 * total_profit / total_revenue`).

    Where it is used
    ----------------
    Called by `InventorySimulator.run` (for `summary_df`, `item_summary_df`, `group_summary_df`)
    and `InventorySimulationResult.summarize`.
    """
    valid_groups = [c for c in (group_cols or []) if c in trajectory_df.columns]
    id_cols = [c for c in (item_id_cols or ["item_id"]) if c in trajectory_df.columns]
    has_econ = all(
        c in trajectory_df.columns
        for c in ("revenue", "purchase_spend", "holding_cost", "shortage_cost", "net_profit")
    )

    if valid_groups:
        grouped = trajectory_df.groupby(valid_groups, observed=True)
    else:
        grouped = [((), trajectory_df)]

    is_float_qty = bool(
        "demand" in trajectory_df.columns and pd.api.types.is_float_dtype(trajectory_df["demand"].dtype)
    )
    so_eps = 1e-9 if is_float_qty else 0.0

    rows = []
    for g_key, gdf in grouped:
        if not isinstance(g_key, tuple):
            g_key = (g_key,)
        n_item_days = len(gdf)
        n_days = gdf[period_col].nunique() if period_col in gdf.columns else n_item_days
        n_items = gdf[id_cols].drop_duplicates().shape[0] if id_cols else max(1, n_item_days // max(1, n_days))

        has_exp_col = "expired" in gdf.columns
        imm_series = (
            gdf["immediate_sold"]
            if "immediate_sold" in gdf.columns
            else (gdf["demand"] - np.minimum(gdf["demand"], gdf["lost_sales"]))
        )
        if is_float_qty:
            tot_demand: int | float = round(float(gdf["demand"].sum()), 4)
            tot_sold: int | float = round(float(gdf["sold"].sum()), 4)
            raw_imm_sold = float(imm_series.sum())
            tot_imm_sold: int | float = round(raw_imm_sold, 4)
            tot_lost: int | float = round(float(gdf["lost_sales"].sum()), 4)
            tot_ordered: int | float = round(float(gdf["order_placed"].sum()), 4)
            tot_arrivals: int | float = round(float(gdf["arrivals"].sum()), 4)
            raw_exp = float(gdf["expired"].sum()) if has_exp_col else 0.0
            tot_expired: int | float = round(raw_exp, 4)
            raw_dem = float(gdf["demand"].sum())
            raw_sold = float(gdf["sold"].sum())
        else:
            tot_demand = int(gdf["demand"].sum())
            tot_sold = int(gdf["sold"].sum())
            tot_imm_sold = int(imm_series.sum())
            raw_imm_sold = float(tot_imm_sold)
            tot_lost = int(gdf["lost_sales"].sum())
            tot_ordered = int(gdf["order_placed"].sum())
            tot_arrivals = int(gdf["arrivals"].sum())
            tot_expired = int(gdf["expired"].sum()) if has_exp_col else 0
            raw_exp = float(tot_expired)
            raw_dem = float(tot_demand)
            raw_sold = float(tot_sold)

        fill_rate = float(raw_imm_sold / raw_dem) if raw_dem > 0.0 else 1.0
        stockout_freq = float((gdf["lost_sales"] > so_eps).mean()) if n_item_days > 0 else 0.0
        cycle_sl = 1.0 - stockout_freq
        waste_denom = raw_sold + raw_exp
        waste_rate = float(raw_exp / waste_denom) if waste_denom > 0.0 else 0.0

        avg_target = float(gdf["target_inventory"].mean()) if (n_item_days > 0 and "target_inventory" in gdf.columns) else 0.0
        avg_closing = float(gdf["closing_inv"].mean()) if n_item_days > 0 else 0.0
        avg_on_hand = float(gdf["on_hand_before_demand"].mean()) if n_item_days > 0 else 0.0
        avg_in_transit = float(gdf["in_transit_end"].mean()) if n_item_days > 0 else 0.0
        turnover = float(raw_sold / avg_closing) if avg_closing > 0.0 else np.nan

        row: dict[str, Any] = {
            **dict(zip(valid_groups, g_key)),
            "n_items": int(n_items),
            "n_periods": int(n_days),
            "n_item_periods": int(n_item_days),
            "n_days": int(n_days),
            "n_item_days": int(n_item_days),
            "total_demand": tot_demand,
            "total_sold": tot_sold,
            "total_immediate_sold": tot_imm_sold,
            "total_lost_sales": tot_lost,
            "total_ordered": tot_ordered,
            "total_arrivals": tot_arrivals,
            "total_expired": tot_expired,
            "waste_rate": round(waste_rate, 4),
            "fill_rate": round(fill_rate, 4),
            "cycle_service_level": round(cycle_sl, 4),
            "stockout_frequency": round(stockout_freq, 4),
            "avg_target_inventory": round(avg_target, 2),
            "avg_closing_inv": round(avg_closing, 2),
            "avg_on_hand": round(avg_on_hand, 2),
            "avg_in_transit": round(avg_in_transit, 2),
            "inventory_turnover": round(turnover, 4) if np.isfinite(turnover) else np.nan,
        }
        if has_econ:
            rev = float(gdf["revenue"].sum())
            pur = float(gdf["purchase_spend"].sum())
            hld = float(gdf["holding_cost"].sum())
            sht = float(gdf["shortage_cost"].sum())
            spl = float(gdf["spoilage_cost"].sum()) if "spoilage_cost" in gdf.columns else 0.0
            prf = float(gdf["net_profit"].sum())
            row.update({
                "total_revenue": round(rev, 2),
                "total_purchase_cost": round(pur, 2),
                "total_holding_cost": round(hld, 2),
                "total_shortage_cost": round(sht, 2),
                "total_spoilage_cost": round(spl, 2),
                "total_profit": round(prf, 2),
                "profit_margin_pct": round(100.0 * prf / rev, 2) if rev > 0.0 else np.nan,
            })
            if "operational_cost" in gdf.columns:
                cogs = float(gdf["cogs_sold"].sum())
                lmc = float(gdf["lost_margin_cost"].sum())
                und = float(gdf["underage_cost"].sum())
                opc = float(gdf["operational_cost"].sum())
                aprf = float(gdf["accrual_profit"].sum())
                row.update({
                    "total_cogs_sold": round(cogs, 2),
                    "total_lost_margin_cost": round(lmc, 2),
                    "total_underage_cost": round(und, 2),
                    "total_operational_cost": round(opc, 2),
                    "total_accrual_profit": round(aprf, 2),
                    "operational_cost_pct_rev": round(100.0 * opc / rev, 2) if rev > 0.0 else np.nan,
                })
        rows.append(row)

    return pd.DataFrame(rows)

@dataclass
class InventorySimulationResult:
    """
    Container for multi-period inventory simulation outputs and KPIs.

    Attributes
    ----------
    trajectory_df : pd.DataFrame
        Item-by-period simulation log over the scored evaluation window (excluding any
        `warmup_periods` prefix) with columns `opening_inv`, `arrivals`,
        `on_hand_before_demand`, `in_transit_before_order`, `inventory_position`,
        `target_inventory`, `order_placed`, `lead_time_drawn`, `demand`, `sold`,
        `lost_sales`, `closing_inv`, `in_transit_end` (and financial columns when
        prices/costs are provided).
    summary_df : pd.DataFrame
        Single-row overall KPI summary across all simulated items and scored evaluation periods.
    item_summary_df : pd.DataFrame
        Per-item KPI breakdown grouped by `item_id_cols` over the scored evaluation periods.
    group_summary_df : pd.DataFrame | None
        Optional KPI breakdown grouped by user-specified `group_cols` (e.g., `store_id` or `cat_id`).
    mc_summary_df : pd.DataFrame | None
        Optional Monte Carlo summary table (`mean`, `std`, `p05`, `p95`) when `n_mc_simulations > 1`.
    warmup_trajectory_df : pd.DataFrame | None
        Optional item-by-period simulation log for the excluded transient burn-in window when
        `warmup_periods > 0`.
    warmup_periods : int
        Number of transient warm-up periods excluded prior to the scored evaluation window.
    """
    trajectory_df: pd.DataFrame
    summary_df: pd.DataFrame
    item_summary_df: pd.DataFrame
    group_summary_df: pd.DataFrame | None = None
    mc_summary_df: pd.DataFrame | None = None
    item_id_cols: list[str] | None = None
    period_col: str = "day"
    warmup_trajectory_df: pd.DataFrame | None = None
    warmup_periods: int = 0
    quantity_dtype: str = "int"

    @property
    def warmup_days(self) -> int:
        """Backward-compatible alias for `warmup_periods`."""
        return self.warmup_periods

    def summarize(self, group_cols: list[str] | None = None) -> pd.DataFrame:
        """Computes simulation KPIs grouped by any subset of columns on `trajectory_df`."""
        return compute_simulation_kpis(
            self.trajectory_df,
            group_cols=group_cols,
            item_id_cols=self.item_id_cols,
            period_col=self.period_col,
        )
