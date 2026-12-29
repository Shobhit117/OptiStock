"""Calibration, PIT histogram, and quantile WMAPE explorer charts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from svgflow import (
    DataFramePlots,
    Figure,
    Plot,
    PlotStyle,
)
from svgflow.dataframe_plots import nice_axis

from opti_stock.reporting.charts.core import _safe_nice_axis
from opti_stock.reporting.labels import (
    fmt_group,
    fmt_lead_time,
    fmt_model,
    fmt_target,
    model_visual_spec,
    policy_visual_spec,
)


def make_calibration_explorer(cov_df: pd.DataFrame, *, prefix: str = "DDLT") -> DataFramePlots:
    """Multi-model reliability diagram + calibration-gap 1x2 Figure with outside right `Figure.addLegend`."""
    df = cov_df.copy()
    key_col = "lead_time_profile" if "lead_time_profile" in df.columns else "target"
    if key_col not in df.columns:
        df["scope"] = "Overall"
        key_col = "scope"

    df["scope_label"] = df[key_col].map(fmt_lead_time if key_col == "lead_time_profile" else fmt_target)
    df["group_label"] = df["group"].map(fmt_group) if "group" in df.columns else "All SKUs (Overall)"

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Figure:
        sub = pd.DataFrame(rows).sort_values(["model", "level"])
        style = PlotStyle.theme("ocean", base_size=12)
        fig = Figure(
            450,
            1020,
            rows=1,
            cols=2,
            title=f"{prefix} Probabilistic Calibration · {key['scope_label']} · {key['group_label']}",
            style=style,
            wspace="auto",
            padding="auto",
            align_axes=True,
            background="white",
        )
        lvls_pct = sub["level"].to_numpy(dtype=np.float64) * 100.0
        cov_pct = sub["pit_coverage"].to_numpy(dtype=np.float64) * 100.0
        lo = max(0.0, min(float(np.nanmin(lvls_pct)), float(np.nanmin(cov_pct))) - 3.0)
        hi = min(101.5, max(float(np.nanmax(lvls_pct)), float(np.nanmax(cov_pct))) + 2.0)
        _, _, c_ticks = nice_axis(lo, min(100.0, hi), target=6, snap=False)

        ax0 = fig.subplot(
            0, 0, x_range=(lo, hi), y_range=(lo, hi),
            caption="Reliability Curve (Discrete-Corrected PIT Coverage vs. Nominal)",
        )
        ax0.addAxes(directed=False)
        ax0.addTicksX([(v, f"{v:g}%") for v, _ in c_ticks], grid=True)
        ax0.addTicksY([(v, f"{v:g}%") for v, _ in c_ticks], grid=True)
        ax0.addAbLine(color="#64748b", thickness=1.7, dashed=True, label="Ideal Calibrated")

        gaps = sub["gap_pp"].to_numpy(dtype=np.float64)
        glo, ghi, gticks = _safe_nice_axis(np.append(gaps, [-1.0, 1.0]), target=6, include_zero=True)
        xlo = max(0.0, float(np.nanmin(lvls_pct)) - 3.0)
        xhi = min(101.5, float(np.nanmax(lvls_pct)) + 2.0)
        _, _, xticks = nice_axis(xlo, min(100.0, xhi), target=6, snap=False)

        ax1 = fig.subplot(
            0, 1, x_range=(xlo, xhi), y_range=(glo, ghi),
            caption="Calibration Gap (Empirical PIT - Nominal, percentage points)",
        )
        ax1.addAxes(directed=False)
        ax1.addTicksX([(v, f"{v:g}%") for v, _ in xticks], grid=True)
        ax1.addTicksY([(v, f"{v:+g} pp") for v, _ in gticks], grid=True)
        ax1.addHLine(0.0, color="#64748b", thickness=1.6, dashed=True, label="Ideal Calibrated")

        for idx, mdl in enumerate(sorted(sub["model"].unique())):
            g = sub[sub["model"] == mdl].sort_values("level")
            xs = g["level"].to_numpy(dtype=np.float64) * 100.0
            ys = g["pit_coverage"].to_numpy(dtype=np.float64) * 100.0
            gp = g["gap_pp"].to_numpy(dtype=np.float64)
            color, dashed, marker = model_visual_spec(idx)
            lbl = fmt_model(mdl)
            tips = [
                f"{lbl} @ {x:.0f}%: PIT Cov={y:.2f}% (Gap={d:+.2f} pp)"
                for x, y, d in zip(xs, ys, gp)
            ]
            ax0.addPlot(xs, ys, color=color, thickness=2.3, dashed=dashed, marker=marker, label=lbl, tooltip=tips)
            ax1.addPlot(xs, gp, color=color, thickness=2.3, dashed=dashed, marker=marker, label=lbl, tooltip=tips)

        ax0.addAxisLabels("Nominal Target Coverage (%)", "Empirical PIT Coverage (%)")
        ax1.addAxisLabels("Nominal Target Coverage (%)", "Calibration Gap (pp)")
        fig.addLegend(anchor="right", title="Forecaster")
        return fig

    return DataFramePlots(
        df,
        keys=["scope_label", "group_label"],
        x="level",
        y="pit_coverage",
        dropdowns=2,
        sort_keys=False,
        render=_render,
    )

def make_pit_histogram_explorer(hist_df: pd.DataFrame, *, prefix: str = "DDLT") -> DataFramePlots:
    """PIT decile histogram explorer with Uniform = 1.0 reference line and outside right legend."""
    df = hist_df.copy()
    key_col = "lead_time_profile" if "lead_time_profile" in df.columns else "target"
    if key_col not in df.columns:
        df["scope"] = "Overall"
        key_col = "scope"

    df["scope_label"] = df[key_col].map(fmt_lead_time if key_col == "lead_time_profile" else fmt_target)
    df["group_label"] = df["group"].map(fmt_group) if "group" in df.columns else "All SKUs (Overall)"
    df["model_label"] = df["model"].map(fmt_model)

    global_max = float(df["density"].max()) if not df.empty else 1.5
    if "density_section_std" in df.columns:
        global_max = max(global_max, float((df["density"] + df["density_section_std"].fillna(0)).max()))
    _, y_hi, y_ticks = nice_axis(0.0, max(1.4, global_max * 1.08), target=6, include_zero=True)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Plot:
        sub = pd.DataFrame(rows).sort_values("lower")
        centers = ((sub["lower"] + sub["upper"]) / 2.0).to_numpy(dtype=np.float64)
        dens = sub["density"].to_numpy(dtype=np.float64)
        stds = (
            sub["density_section_std"].fillna(0.0).to_numpy(dtype=np.float64)
            if "density_section_std" in sub.columns
            else None
        )

        p = Plot(
            440,
            900,
            x_range=(0.0, 1.0),
            y_range=(0.0, y_hi),
            style=PlotStyle.theme("ocean", base_size=12),
            background="white",
        )
        p.addAxes(directed=False)
        p.addTicksX([(i / 10.0, f"{i / 10.0:.1f}") for i in range(11)], grid=False)
        p.addTicksY(y_ticks, grid=True)

        tips = [
            f"PIT [{lo:.1f}, {hi:.1f}): density = {d:.3f} (ideal = 1.000)"
            for lo, hi, d in zip(sub["lower"], sub["upper"], dens)
        ]
        p.addBarPlot(
            centers, dens, _y=0.0, color="#0284c7", bar_width="auto",
            corner_radius=3, opacity=0.88, label="Empirical PIT Density", tooltip=tips,
        )
        if stds is not None and np.any(stds > 0):
            p.addErrorBars(centers, dens, yerr=stds, color="#0f172a", thickness=1.5, cap_size=6)
        p.addHLine(1.0, color="#dc2626", thickness=2.1, dashed=True, label=r"Calibrated $\mathcal{U}(0, 1)$")
        p.addAxisLabels(r"Probability Integral Transform $\bar{F}_{\text{PIT}}(u)$", "Bin Density")
        p.addTitle(f"{prefix} PIT Histogram · {key['model_label']} · {key['scope_label']} ({key['group_label']})")
        p.addLegend(anchor="right")
        return p

    return DataFramePlots(
        df,
        keys=["scope_label", "model_label", "group_label"],
        x="lower",
        y="density",
        dropdowns=3,
        sort_keys=False,
        render=_render,
        description="A flat histogram near 1.0 indicates calibrated predictive distributions; U-shapes indicate under-dispersion and hump-shapes indicate over-dispersion.",
    )

def make_wmape_explorer(wmape_df: pd.DataFrame) -> DataFramePlots:
    """Multi-model Quantile WMAPE & Pinball WMAPE 1x2 Figure with outside right `Figure.addLegend`."""
    df = wmape_df[wmape_df["quantile"] != "mean"].copy()
    if "quantile_level" not in df.columns:
        df["quantile_level"] = df["quantile"].astype(str).str.removeprefix("q").astype(float)
    df["target_label"] = df["target"].map(fmt_target)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Figure:
        sub = pd.DataFrame(rows).sort_values(["model", "quantile_level"])
        style = PlotStyle.theme("ocean", base_size=12)
        fig = Figure(
            450,
            1020,
            rows=1,
            cols=2,
            title=f"Multi-Quantile Forecast Accuracy · {key['target_label']}",
            style=style,
            wspace="auto",
            padding="auto",
            align_axes=True,
            background="white",
        )
        p_lo, p_hi, p_ticks = _safe_nice_axis(sub["pinball_wmape"].to_numpy(), target=6, include_zero=True)
        w_lo, w_hi, w_ticks = _safe_nice_axis(sub["wmape"].to_numpy(), target=6, include_zero=True)
        x_ticks = [(0.05, "5%"), (0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (0.95, "95%")]

        ax0 = fig.subplot(
            0, 0, x_range=(0.0, 1.02), y_range=(p_lo, p_hi),
            caption="Normalized Pinball Loss (Pinball WMAPE %, lower = better)",
        )
        ax0.addAxes(directed=False)
        ax0.addTicksX(x_ticks, grid=True)
        ax0.addTicksY([(v, f"{v:g}%") for v, _ in p_ticks], grid=True)

        ax1 = fig.subplot(
            0, 1, x_range=(0.0, 1.02), y_range=(w_lo, w_hi),
            caption="Quantile Point WMAPE (%) across Alpha",
        )
        ax1.addAxes(directed=False)
        ax1.addTicksX(x_ticks, grid=True)
        ax1.addTicksY([(v, f"{v:g}%") for v, _ in w_ticks], grid=True)

        for idx, mdl in enumerate(sorted(sub["model"].unique())):
            g = sub[sub["model"] == mdl].sort_values("quantile_level")
            xs = g["quantile_level"].to_numpy(dtype=np.float64)
            pw = g["pinball_wmape"].to_numpy(dtype=np.float64)
            wm = g["wmape"].to_numpy(dtype=np.float64)
            color, dashed, marker = model_visual_spec(idx)
            lbl = fmt_model(mdl)
            tips = [f"{lbl} (q={x:.2f}): Pinball WMAPE={p:.2f}%, WMAPE={w:.2f}%" for x, p, w in zip(xs, pw, wm)]
            ax0.addPlot(xs, pw, color=color, thickness=2.3, dashed=dashed, marker=marker, label=lbl, tooltip=tips)
            ax1.addPlot(xs, wm, color=color, thickness=2.3, dashed=dashed, marker=marker, label=lbl, tooltip=tips)

        ax0.addAxisLabels(r"Target Quantile $\alpha$", "Pinball WMAPE (%)")
        ax1.addAxisLabels(r"Target Quantile $\alpha$", "WMAPE (%)")
        fig.addLegend(anchor="right", title="Forecaster")
        return fig

    return DataFramePlots(
        df,
        keys=["target_label"],
        x="quantile_level",
        y="pinball_wmape",
        dropdowns=1,
        sort_keys=False,
        render=_render,
    )
