"""Newsvendor savings heatmaps, budget explorers, stacked costs, rainclouds, and ECDFs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from svgflow import (
    DataFramePlots,
    Figure,
    Plot,
    PlotStyle,
)

from opti_stock.reporting.charts.core import _safe_nice_axis
from opti_stock.reporting.labels import (
    BUDGET_ORDER,
    LEAD_TIME_ORDER,
    SCENARIO_ORDER,
    fmt_budget,
    fmt_group,
    fmt_lead_time,
    fmt_model,
    fmt_policy,
    fmt_scenario,
    is_hybrid_kings,
    is_kings_baseline,
    policy_visual_spec,
)


def build_newsvendor_savings_heatmap(nv_df: pd.DataFrame, *, height: int = 450, width: int = 1080) -> Plot | None:
    """7x5 heatmap of Best DDLT Policy Operational Cost Saving (%) relying on svgflow 1.4 auto-margins."""
    if nv_df.empty or not {"lead_time_profile", "economic_scenario"}.issubset(nv_df.columns):
        return None
    ddlt_rows = nv_df[nv_df["policy"].str.startswith("nv_ddlt_")].copy()
    if ddlt_rows.empty:
        return None

    best_cell = (
        ddlt_rows.groupby(["lead_time_profile", "economic_scenario", "budget_regime"], as_index=False)[
            "cost_saving_pct_vs_kings_ceil"
        ]
        .max()
        .groupby(["lead_time_profile", "economic_scenario"], as_index=False)["cost_saving_pct_vs_kings_ceil"]
        .mean()
    )
    lts = [lt for lt in LEAD_TIME_ORDER if lt in set(best_cell["lead_time_profile"])]
    scens = [sc for sc in SCENARIO_ORDER if sc in set(best_cell["economic_scenario"])]
    if len(lts) < 2 or len(scens) < 2:
        return None

    piv = best_cell.pivot(
        index="lead_time_profile", columns="economic_scenario", values="cost_saving_pct_vs_kings_ceil"
    ).reindex(index=lts, columns=scens)
    mat = piv.to_numpy(dtype=np.float64)

    p = Plot(
        height,
        width,
        x_range=(0, len(scens)),
        y_range=(0, len(lts)),
        style=PlotStyle.theme("ocean", base_size=11.5),
        background="white",
    )
    p.addHeatmap(
        mat,
        x_labels=[fmt_scenario(s) for s in scens],
        y_labels=[fmt_lead_time(l) for l in lts],
        x_rotation="auto",
        cmap="ylgnbu",
        vmin=min(0.0, float(np.nanmin(mat))),
        vmax=float(np.nanmax(mat)),
        colorbar=True,
        colorbar_label="Cost Saving (%)",
        annotate="{:+.1f}%",
        cell_border="white",
        cell_thickness=1.8,
    )
    p.addTitle("Best DDLT Operational Cost Reduction (%) vs. King's Newsvendor (Mean Across 4 Budgets)")
    return p

def make_newsvendor_budget_explorer(nv_df: pd.DataFrame) -> DataFramePlots:
    """1x2 Newsvendor Cost ($K) & Cost Saving (%) vs. Budget explorer with outside bottom `Figure.addLegend`."""
    df = nv_df.copy()
    df["lead_time_label"] = df["lead_time_profile"].map(fmt_lead_time)
    df["scenario_label"] = df["economic_scenario"].map(fmt_scenario)
    order_map = {b: i for i, b in enumerate(BUDGET_ORDER)}
    df["budget_idx"] = df["budget_regime"].map(order_map).fillna(99).astype(int)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Figure:
        sub = pd.DataFrame(rows).sort_values(["policy", "budget_idx"])
        style = PlotStyle.theme("ocean", base_size=12)
        fig = Figure(
            450,
            1100,
            rows=1,
            cols=2,
            title=f"Multi-Product Newsvendor Economics · {key['lead_time_label']} · {key['scenario_label']}",
            style=style,
            wspace="auto",
            padding="auto",
            align_axes=True,
            background="white",
        )
        present_budgets = [b for b in BUDGET_ORDER if b in set(sub["budget_regime"])]
        x_map = {b: float(i) for i, b in enumerate(present_budgets)}
        x_ticks = [(float(i), fmt_budget(b, short=True)) for i, b in enumerate(present_budgets)]
        x_hi = max(1.0, len(present_budgets) - 1.0)

        cost_k = sub["total_operational_cost"].to_numpy(dtype=np.float64) / 1000.0
        sav_pct = sub["cost_saving_pct_vs_kings_ceil"].to_numpy(dtype=np.float64)
        clo, chi, cticks = _safe_nice_axis(cost_k, target=6)
        slo, shi, sticks = _safe_nice_axis(np.append(sav_pct, 0.0), target=6, include_zero=True)

        ax0 = fig.subplot(
            0, 0, x_range=(-0.25, x_hi + 0.25), y_range=(clo, chi),
            caption="Total Operational Cost ($K, lower = better)",
        )
        ax0.addAxes(directed=False)
        ax0.addTicksX(x_ticks, grid=True)
        ax0.addTicksY([(v, f"${v:,.0f}K") for v, _ in cticks], grid=True)

        ax1 = fig.subplot(
            0, 1, x_range=(-0.25, x_hi + 0.25), y_range=(slo, shi),
            caption="Cost Saving vs. King's Newsvendor Ceiling (%, higher = better)",
        )
        ax1.addAxes(directed=False)
        ax1.addTicksX(x_ticks, grid=True)
        ax1.addTicksY([(v, f"{v:+g}%") for v, _ in sticks], grid=True)
        ax1.addHLine(0.0, color="#64748b", thickness=1.5, dashed=True)

        policies = sorted(
            sub["policy"].unique(),
            key=lambda p: (0 if is_kings_baseline(p) else (1 if is_hybrid_kings(p) else 2), p),
        )
        for idx, pol in enumerate(policies):
            g = sub[sub["policy"] == pol].sort_values("budget_idx")
            xs = np.array([x_map[b] for b in g["budget_regime"]], dtype=np.float64)
            yc = g["total_operational_cost"].to_numpy(dtype=np.float64) / 1000.0
            ys = g["cost_saving_pct_vs_kings_ceil"].to_numpy(dtype=np.float64)
            fr = g["fill_rate"].to_numpy(dtype=np.float64) * 100.0

            color, dashed, thick, marker = policy_visual_spec(pol, idx)
            lbl = fmt_policy(pol)

            tips = [
                f"{lbl} ({fmt_budget(b, short=True)}): Cost=${c:,.1f}K, Saving={s:+.2f}%, Fill={f:.1f}%"
                for b, c, s, f in zip(g["budget_regime"], yc, ys, fr)
            ]
            ax0.addPlot(xs, yc, color=color, thickness=thick, dashed=dashed, marker=marker, label=lbl, tooltip=tips)
            ax1.addPlot(xs, ys, color=color, thickness=thick, dashed=dashed, marker=marker, label=lbl, tooltip=tips)

        ax0.addAxisLabels("Working-Capital Budget Regime", "Total Operational Cost ($K)")
        ax1.addAxisLabels("Working-Capital Budget Regime", "Cost Saving vs. King's Ceil (%)")
        fig.addLegend(anchor="bottom", title="Newsvendor Policy")
        return fig

    return DataFramePlots(
        df,
        keys=["lead_time_label", "scenario_label"],
        x="budget_idx",
        y="total_operational_cost",
        dropdowns=2,
        sort_keys=False,
        render=_render,
    )

def build_stacked_cost_plot(
    sub_df: pd.DataFrame,
    *,
    title: str = "Operational Cost Composition by Policy",
    height: int = 450,
    width: int = 960,
) -> Plot:
    """True stacked bar chart relying on svgflow 1.4 auto-margins and outside right legend."""
    sub = sub_df.sort_values("total_operational_cost", ascending=True).reset_index(drop=True)
    n = len(sub)
    xs = np.arange(n, dtype=np.float64)
    hold = sub["total_holding_cost"].to_numpy(dtype=np.float64) / 1000.0
    margin = sub["total_lost_margin_cost"].to_numpy(dtype=np.float64) / 1000.0
    short = sub["total_shortage_cost"].to_numpy(dtype=np.float64) / 1000.0
    top1 = hold + margin
    top2 = top1 + short
    _, y_hi, y_ticks = _safe_nice_axis(top2, target=6, include_zero=True)

    p = Plot(
        height,
        width,
        x_range=(-0.6, max(0.6, n - 0.4)),
        y_range=(0.0, y_hi),
        style=PlotStyle.theme("ocean", base_size=11.5),
        background="white",
    )
    p.addAxes(directed=False)
    labels = [fmt_policy(pol) for pol in sub["policy"]]
    p.addTicksX([(float(i), lbl) for i, lbl in enumerate(labels)], grid=False)
    p.addTicksY([(v, f"${v:,.0f}K") for v, _ in y_ticks], grid=True)

    p.addBarPlot(
        xs, hold, _y=0.0, color="#0d9488", bar_width="auto", label="Holding Cost",
        tooltip=[f"{labels[i]}: Holding = ${hold[i]:,.1f}K (Total = ${top2[i]:,.1f}K)" for i in range(n)],
    )
    p.addBarPlot(
        xs, top1, _y=hold, color="#f59e0b", bar_width="auto", label="Lost-Margin Cost",
        tooltip=[f"{labels[i]}: Lost Margin = ${margin[i]:,.1f}K (Total = ${top2[i]:,.1f}K)" for i in range(n)],
    )
    p.addBarPlot(
        xs, top2, _y=top1, color="#e11d48", bar_width="auto", label="Goodwill Shortage Penalty",
        tooltip=[f"{labels[i]}: Shortage Penalty = ${short[i]:,.1f}K (Total = ${top2[i]:,.1f}K)" for i in range(n)],
    )
    p.addAxisLabels(None, "Operational Cost ($K)")
    p.addTitle(title)
    p.addLegend(anchor="right", title="Cost Component")
    return p

def make_newsvendor_stacked_cost_explorer(nv_df: pd.DataFrame) -> DataFramePlots:
    """Stacked operational cost breakdown across all policies for any (lead-time, scenario, budget)."""
    df = nv_df.copy()
    df["lead_time_label"] = df["lead_time_profile"].map(fmt_lead_time)
    df["scenario_label"] = df["economic_scenario"].map(fmt_scenario)
    df["budget_label"] = df["budget_regime"].map(fmt_budget)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Plot:
        sub = pd.DataFrame(rows)
        t = f"Stacked Cost Breakdown · {key['lead_time_label']} · {key['scenario_label']} ({key['budget_label']})"
        return build_stacked_cost_plot(sub, title=t)

    return DataFramePlots(
        df,
        keys=["lead_time_label", "scenario_label", "budget_label"],
        x="policy",
        y="total_operational_cost",
        dropdowns=3,
        sort_keys=False,
        render=_render,
        description="Policies are sorted left-to-right from lowest to highest total operational cost ($K). Click legend entries on the right to hide or solo cost components.",
    )

def make_newsvendor_sbc_regime_explorer(nv_regime_df: pd.DataFrame) -> DataFramePlots:
    """SBC Demand Regime (Smooth, Erratic, Intermittent, Lumpy) stacked cost & fill-rate explorer."""
    df = nv_regime_df.copy()
    df["lead_time_label"] = df["lead_time_profile"].map(fmt_lead_time)
    df["scenario_label"] = df["economic_scenario"].map(fmt_scenario)
    df["budget_label"] = df["budget_regime"].map(fmt_budget)
    df["regime_label"] = df["demand_regime_name"].map(fmt_group)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Plot:
        sub = pd.DataFrame(rows)
        t = f"{key['regime_label']} · {key['lead_time_label']} · {key['scenario_label']} ({key['budget_label']})"
        return build_stacked_cost_plot(sub, title=t)

    return DataFramePlots(
        df,
        keys=["regime_label", "lead_time_label", "scenario_label", "budget_label"],
        x="policy",
        y="total_operational_cost",
        dropdowns=4,
        sort_keys=False,
        render=_render,
    )

def build_newsvendor_savings_raincloud(
    nv_df: pd.DataFrame,
    *,
    height: int = 470,
    width: int = 1100,
) -> Plot | None:
    """Half-violin raincloud plot of cell-level cost savings (%) vs. King's Ceil across all regime cells."""
    if nv_df.empty or "cost_saving_pct_vs_kings_ceil" not in nv_df.columns:
        return None
    sub = nv_df[nv_df["policy"] != "nv_kings_ceil"].copy()
    if sub.empty:
        return None

    pol_order = (
        sub.groupby("policy")["cost_saving_pct_vs_kings_ceil"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    samples: list[np.ndarray] = []
    labels: list[str] = []
    colors: list[str] = []
    for idx, pol in enumerate(pol_order):
        vals = sub.loc[sub["policy"] == pol, "cost_saving_pct_vs_kings_ceil"].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size >= 2 and float(np.std(vals)) > 1e-9:
            samples.append(vals)
            labels.append(fmt_policy(pol))
            colors.append(policy_visual_spec(pol, idx)[0])

    if len(samples) < 2:
        return None

    all_vals = np.concatenate(samples)
    ylo, yhi, yticks = _safe_nice_axis(np.append(all_vals, 0.0), target=6, include_zero=True)
    n_cells = int(nv_df.groupby([c for c in ("lead_time_profile", "economic_scenario", "budget_regime") if c in nv_df.columns]).ngroups) if any(
        c in nv_df.columns for c in ("lead_time_profile", "economic_scenario", "budget_regime")
    ) else len(samples[0])

    p = Plot(
        height,
        width,
        x_range=(-0.6, len(samples) - 0.35),
        y_range=(ylo, yhi),
        style=PlotStyle.theme("ocean", base_size=11.5),
        background="white",
    )
    p.addAxes(directed=False)
    p.addTicksY([(v, f"{v:+g}%") for v, _ in yticks], grid=True)
    p.addViolinPlot(
        samples,
        positions=list(range(len(samples))),
        side="right",
        color=colors,
        show_box=True,
        show_means=True,
        show_points=True,
        labels=labels,
        grid=False,
    )
    p.addHLine(0.0, color="#334155", thickness=1.5, dashed=True, label="King's Ceil Break-Even (0%)")
    p.addAxisLabels(None, "Cell-Level Cost Saving vs. King's Ceil (%)")
    p.addTitle(f"Distribution of Operational Cost Savings Across {n_cells} Regime Cells (Raincloud)")
    p.addLegend(anchor="auto")
    return p

def build_newsvendor_savings_ecdf(
    nv_df: pd.DataFrame,
    *,
    height: int = 450,
    width: int = 1080,
) -> Plot | None:
    """Complementary ECDF (survival curve) showing share of regime cells beating King's Ceil by > x%."""
    if nv_df.empty or "cost_saving_pct_vs_kings_ceil" not in nv_df.columns:
        return None
    sub = nv_df[nv_df["policy"] != "nv_kings_ceil"].copy()
    if sub.empty:
        return None

    pol_order = (
        sub.groupby("policy")["cost_saving_pct_vs_kings_ceil"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    series_list: list[tuple[str, np.ndarray, int]] = []
    for idx, pol in enumerate(pol_order):
        vals = sub.loc[sub["policy"] == pol, "cost_saving_pct_vs_kings_ceil"].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size >= 2:
            series_list.append((pol, vals, idx))

    if len(series_list) < 2:
        return None

    all_vals = np.concatenate([v for _, v, _ in series_list])
    xlo, xhi, _ = _safe_nice_axis(np.append(all_vals, 0.0), target=6)
    p = Plot(
        height,
        width,
        x_range=(xlo, xhi),
        y_range=(0.0, 1.03),
        style=PlotStyle.theme("ocean", base_size=11.5),
        background="white",
    )
    p.easyAxes(directed=False, grid=True, ticks_per_unit=0.018, xformat="{:+.0f}%", yformat="{:.0%}")
    for pol, vals, idx in series_list:
        color, dashed, thick, _ = policy_visual_spec(pol, idx)
        p.addEcdf(
            vals,
            complementary=True,
            color=color,
            thickness=thick,
            dashed=dashed,
            label=fmt_policy(pol),
        )
    p.addVLine(0.0, color="#334155", thickness=1.5, dashed=True, label="Break-Even (0%)")
    p.addAxisLabels("Operational Cost Saving Threshold $x$ (%)", r"Share of Regime Cells $\mathbb{P}(\text{Saving} > x)$")
    p.addTitle("Stochastic Dominance Across Regime Cells: Complementary ECDF of Cost Savings")
    p.addLegend(anchor="right", title="Newsvendor Policy")
    return p
