"""Publication-quality svgflow 1.4+ figures, architecture flows, and interactive DataFramePlots."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from svgflow import DataFramePlots, Figure, Flow, FlowStyle, PALETTES, Plot, PlotStyle
from svgflow.dataframe_plots import nice_axis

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
    fmt_target,
    is_hybrid_kings,
    is_kings_baseline,
)

if TYPE_CHECKING:
    from opti_stock.distributions.discrete import DiscreteDistribution

_PALETTE: tuple[str, ...] = tuple(PALETTES["ocean"]) + tuple(PALETTES["vibrant"])


def _safe_nice_axis(
    values: np.ndarray | list[float],
    *,
    target: int = 6,
    include_zero: bool = False,
    pad_frac: float = 0.05,
) -> tuple[float, float, list[tuple[float, str]]]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0, [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]
    lo = float(arr.min())
    hi = float(arr.max())
    if lo == hi:
        delta = max(abs(lo) * 0.1, 1.0)
        lo -= delta
        hi += delta
    else:
        span = hi - lo
        if not (include_zero and lo >= 0):
            lo -= span * pad_frac
        hi += span * pad_frac
    return nice_axis(lo, hi, target=target, include_zero=include_zero)


def build_optistock_pipeline_flow(*, height: int = 290, width: int = 1040, theme: str = "ocean") -> Flow:
    """Build an automated DAG of the OptiStock forecasting -> DDLT -> optimization pipeline."""
    dag = Flow(height, width, style=FlowStyle.theme(theme), background="white")
    dag.addGrid(
        [
            [
                None,
                ("sbc", "SBC Demand Regimes\n(Smooth / Lumpy / ...)", "Syntetos-Boylan-Croston ADI & CV² router"),
                ("fcst", "Probabilistic Forecasters\n(Hurdle GLM / XGB / CB)", "Daily horizon distributions t+0 .. t+H-1"),
                None,
            ],
            [
                ("panel", "Panel & Calendar\nFeature Blocks", "Lags, rolling stats, SNAP & calendar events"),
                None,
                ("ddlt", "Numba / FFT DDLT\nDiscrete Convolution", "Exact compound sum over stochastic lead time L+R"),
                ("opt", "Inventory Control &\nNewsvendor Simulation", "Budget-constrained shadow-price solver & simulator"),
            ],
            [
                None,
                ("lt", "Stochastic Lead-Time\nDistribution P(L = l)", "Empirical or parametric supplier lead-time PMF"),
                None,
                None,
            ],
        ],
        connect=[
            ("panel", "sbc"),
            ("sbc", "fcst", "route"),
            ("panel", "lt"),
            ("fcst", "ddlt", "daily PMFs"),
            ("lt", "ddlt", "P(L)"),
            ("ddlt", "opt", "F_DDLT"),
        ],
        elbow=False,
    )
    return dag


def plot_discrete_distribution(
    dist: DiscreteDistribution,
    *,
    title: str | None = None,
    xlabel: str = "Demand (units)",
    show_cdf: bool = True,
    service_levels: tuple[float, ...] = (0.90, 0.95),
    height: int = 430,
    width: int = 1040,
    theme: str = "ocean",
) -> Plot | Figure:
    """Render a DiscreteDistribution PMF (and optional step CDF) as an svgflow Plot or 1x2 Figure."""
    shift = dist.bin_size / 2.0 if dist.bin_size > 1 else 0.0
    xs = np.arange(dist.min, dist.max + 1, dist.bin_size, dtype=np.float64) + shift
    pmf = np.asarray(dist.pmf, dtype=np.float64)
    cdf = np.cumsum(pmf)

    x_pad = max(float(dist.bin_size), (float(xs[-1] - xs[0]) if xs.size > 1 else 2.0) * 0.06)
    x_lo = float(xs[0]) - x_pad
    x_hi = float(xs[-1]) + x_pad
    _, y_hi, y_ticks = _safe_nice_axis(pmf, target=5, include_zero=True)
    _, _, x_ticks = nice_axis(float(xs[0]), float(xs[-1]), target=min(8, max(2, xs.size)))

    style = PlotStyle.theme(theme, base_size=12)
    bar_px = max(4, min(30, int(400 / max(1, xs.size))))

    def _draw_pmf(ax: Plot, *, outside_legend: bool = False) -> None:
        ax.addAxes(directed=False)
        ax.addTicksX(x_ticks, grid=False)
        ax.addTicksY(y_ticks, grid=True)
        tips = [f"k = {x:g}: P(X = k) = {p:.4f}" for x, p in zip(xs, pmf)]
        ax.addBarPlot(xs, pmf, _y=0.0, bar_width=bar_px, corner_radius=2, label="PMF P(X = k)", tooltip=tips)
        mu = float(dist.mean()) if callable(dist.mean) else float(dist.mean)
        ax.addVLine(mu, color="#dc2626", dashed=True, label=f"Mean = {mu:.2f}")
        ax.addAxisLabels(xlabel, "Probability Mass")
        if not show_cdf and title:
            ax.addTitle(title)
        ax.addLegend(anchor="right" if outside_legend else "auto")

    if not show_cdf:
        p = Plot(height, int(width * 0.65), x_range=(x_lo, x_hi), y_range=(0.0, y_hi), style=style, background="white")
        _draw_pmf(p, outside_legend=True)
        return p

    fig = Figure(
        height,
        width,
        rows=1,
        cols=2,
        title=title or "Discrete Predictive Distribution (PMF & Step CDF)",
        style=style,
        wspace=28,
        padding=14,
        background="white",
    )
    ax0 = fig.subplot(0, 0, x_range=(x_lo, x_hi), y_range=(0.0, y_hi), caption="Probability Mass Function")
    _draw_pmf(ax0, outside_legend=False)

    ax1 = fig.subplot(0, 1, x_range=(x_lo, x_hi), y_range=(0.0, 1.05), caption="Cumulative Distribution & Quantiles")
    ax1.addAxes(directed=False)
    ax1.addTicksX(x_ticks, grid=True)
    ax1.addTicksY([(0.0, "0%"), (0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (0.95, "95%"), (1.0, "100%")], grid=True)
    cdf_tips = [f"k = {x:g}: F(k) = {c:.4f}" for x, c in zip(xs, cdf)]
    ax1.addPlot(xs, cdf, step="post", thickness=2.4, label="Step CDF F(k)", tooltip=cdf_tips)
    for sl_color, q in zip(("#d97706", "#059669", "#7c3aed"), service_levels):
        if 0.0 < q < 1.0:
            q_val = float(np.asarray(dist.quantile(q)).ravel()[0])
            ax1.addHLine(q, color=sl_color, dashed=True, thickness=1.3)
            ax1.addVLine(q_val, color=sl_color, dashed=True, thickness=1.3, label=f"q={q:.0%} -> {q_val:g}")
    ax1.addAxisLabels(xlabel, "Cumulative Probability")
    ax1.addLegend(anchor="auto")
    return fig


def expand_policy_views(df: pd.DataFrame) -> pd.DataFrame:
    """Partition policies into comparison views (Headline, Ceiling, Rounded, and All Policies)."""
    frames: list[pd.DataFrame] = []
    headline_set = {
        "kings_trailing_ceil",
        "kings_trailing_round",
        "fcst_kings_xgboost_round",
        "fcst_kings_xgb_count_hurdle_round",
        "ddlt_glm_hurdle_round",
        "ddlt_catboost_round",
        "ddlt_xgboost_round",
        "ddlt_xgb_count_hurdle_round",
        "ddlt_xgb_count_hurdle",
        "ddlt_glm_hurdle",
    }
    n_pols = len(df["policy"].unique())
    head_df = df[df["policy"].isin(headline_set)].copy()
    if not head_df.empty and n_pols > 6:
        frames.append(head_df.assign(policy_view="Headline Policies (King's vs. Hybrid vs. DDLT)"))

    ceil_pols = df[~df["policy"].str.endswith("_round")].copy()
    if not ceil_pols.empty and len(ceil_pols["policy"].unique()) < n_pols:
        frames.append(ceil_pols.assign(policy_view="Ceiling Policies (Exact Discrete Quantile vs. King's Ceil)"))

    round_pols = df[df["policy"].str.endswith("_round")].copy()
    if not round_pols.empty and len(round_pols["policy"].unique()) < n_pols:
        frames.append(round_pols.assign(policy_view="Nearest-Integer Rounded Policies"))

    frames.append(df.assign(policy_view="All Policies (Click Legend to Toggle / Solo)"))
    return pd.concat(frames, ignore_index=True)


def build_pareto_frontier_figure(
    sub_df: pd.DataFrame,
    *,
    title: str = "Service-Level vs. On-Hand Inventory Efficiency Frontier",
    height: int = 450,
    width: int = 1120,
    legend_anchor: str = "bottom",
) -> Figure:
    """Overlay competing replenishment policies on a 1x2 Figure with native `Figure.addLegend`."""
    style = PlotStyle.theme("ocean", base_size=12)
    fig = Figure(
        height,
        width,
        rows=1,
        cols=2,
        title=title,
        style=style,
        wspace=28,
        padding=14,
        background="white",
    )
    if sub_df.empty:
        return fig

    df = sub_df.sort_values(["policy", "target_quantile"]).copy()
    policies = sorted(
        df["policy"].unique(),
        key=lambda p: (0 if is_kings_baseline(p) else (1 if is_hybrid_kings(p) else 2), p),
    )

    x_lo, x_hi, x_ticks = _safe_nice_axis(df["avg_on_hand"].to_numpy(), target=6)
    fr_pct = df["fill_rate"].to_numpy() * 100.0
    csl_pct = df["cycle_service_level"].to_numpy() * 100.0
    fr_lo, fr_hi, fr_ticks = _safe_nice_axis(fr_pct, target=6)
    csl_lo, csl_hi, csl_ticks = _safe_nice_axis(csl_pct, target=6)

    ax_fr = fig.subplot(
        0, 0, x_range=(x_lo, x_hi), y_range=(fr_lo, min(100.4, fr_hi)),
        caption="Fill Rate (%) vs. Avg. On-Hand Stock (upper-left = Pareto superior)",
    )
    ax_fr.addAxes(directed=False)
    ax_fr.addTicksX(x_ticks, grid=True)
    ax_fr.addTicksY([(v, f"{v:g}%") for v, _ in fr_ticks if v <= 100.0], grid=True)

    ax_csl = fig.subplot(
        0, 1, x_range=(x_lo, x_hi), y_range=(csl_lo, min(100.4, csl_hi)),
        caption="Cycle Service Level (%) vs. Avg. On-Hand Stock",
    )
    ax_csl.addAxes(directed=False)
    ax_csl.addTicksX(x_ticks, grid=True)
    ax_csl.addTicksY([(v, f"{v:g}%") for v, _ in csl_ticks if v <= 100.0], grid=True)

    for idx, pol in enumerate(policies):
        g = df[df["policy"] == pol].sort_values("target_quantile")
        xs = g["avg_on_hand"].to_numpy(dtype=np.float64)
        ys_fr = g["fill_rate"].to_numpy(dtype=np.float64) * 100.0
        ys_csl = g["cycle_service_level"].to_numpy(dtype=np.float64) * 100.0
        mask = np.isfinite(xs) & np.isfinite(ys_fr) & np.isfinite(ys_csl)
        if not np.any(mask):
            continue
        xs, ys_fr, ys_csl = xs[mask], ys_fr[mask], ys_csl[mask]
        qs = g["target_quantile"].to_numpy()[mask]
        lost = g["total_lost_sales"].to_numpy()[mask] if "total_lost_sales" in g.columns else np.zeros_like(xs)

        color = "#64748b" if is_kings_baseline(pol) else _PALETTE[idx % len(_PALETTE)]
        dashed = is_kings_baseline(pol) or is_hybrid_kings(pol)
        thick = 2.5 if not dashed else 1.8
        marker = "square" if is_kings_baseline(pol) else ("cross" if is_hybrid_kings(pol) else "circle")
        lbl = fmt_policy(pol)

        tips_fr = [
            f"{lbl} (q={q:.2f}): Fill={fr:.2f}%, On-Hand={oh:.2f}u, Lost={int(ls):,d}"
            for q, fr, oh, ls in zip(qs, ys_fr, xs, lost)
        ]
        tips_csl = [
            f"{lbl} (q={q:.2f}): CSL={cs:.2f}%, On-Hand={oh:.2f}u"
            for q, cs, oh in zip(qs, ys_csl, xs)
        ]

        ax_fr.addPlot(xs, ys_fr, color=color, thickness=thick, dashed=dashed, marker=marker, label=lbl, tooltip=tips_fr)
        ax_csl.addPlot(xs, ys_csl, color=color, thickness=thick, dashed=dashed, marker=marker, label=lbl, tooltip=tips_csl)

    ax_fr.addAxisLabels("Avg. On-Hand Inventory (units / SKU-day)", "Fill Rate (%)")
    ax_csl.addAxisLabels("Avg. On-Hand Inventory (units / SKU-day)", "Cycle Service Level (%)")
    fig.addLegend(anchor=legend_anchor, title="Replenishment Policy")
    return fig


def make_pareto_frontier_explorer(kd_df: pd.DataFrame) -> DataFramePlots:
    """Interactive multi-policy Pareto frontier explorer grouped by lead-time profile & rounding mode."""
    df = kd_df.copy()
    if "lead_time_profile" not in df.columns:
        df["lead_time_profile"] = "overall"
    df["lead_time_label"] = df["lead_time_profile"].map(fmt_lead_time)
    combined = expand_policy_views(df)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Figure:
        sub = pd.DataFrame(rows)
        t = f"{key['lead_time_label']} · {key['policy_view']}"
        return build_pareto_frontier_figure(sub, title=t)

    return DataFramePlots(
        combined,
        keys=["lead_time_label", "policy_view"],
        x="avg_on_hand",
        y="fill_rate",
        dropdowns=2,
        sort_keys=False,
        render=_render,
        description="Points along each curve trace target quantiles q in {0.80, 0.85, 0.90, 0.95, 0.99}. Hover, click, or double-click legend entries below to highlight, toggle, or solo policies.",
    )


def build_iso_service_heatmap(
    iso_df: pd.DataFrame,
    *,
    king_policy: str = "kings_trailing_ceil",
    king_quantile: float = 0.95,
    height: int = 460,
    width: int = 1100,
) -> Plot | None:
    """2D annotated heatmap of Pareto On-Hand Inventory Savings (%) relying on svgflow 1.4 auto-margins."""
    if iso_df.empty or "lead_time_profile" not in iso_df.columns:
        return None
    sub = iso_df[
        (iso_df["king_policy"] == king_policy)
        & (np.isclose(iso_df["king_quantile"].astype(float), king_quantile))
    ].copy()
    if sub.empty:
        sub = iso_df.copy()

    lt_present = [lt for lt in LEAD_TIME_ORDER if lt in set(sub["lead_time_profile"])]
    if not lt_present:
        lt_present = sorted(sub["lead_time_profile"].unique())

    pol_rank = (
        sub.groupby("ddlt_policy")["pareto_on_hand_saving_pct"]
        .mean()
        .sort_values(ascending=False)
    )
    top_pols = list(pol_rank.index[:8])
    if len(lt_present) < 2 or len(top_pols) < 2:
        return None

    piv = sub.pivot_table(
        index="lead_time_profile",
        columns="ddlt_policy",
        values="pareto_on_hand_saving_pct",
        aggfunc="mean",
    ).reindex(index=lt_present, columns=top_pols)

    mat = piv.to_numpy(dtype=np.float64)
    abs_max = max(float(np.nanmax(np.abs(mat))), 5.0)
    p = Plot(
        height,
        width,
        x_range=(0, len(top_pols)),
        y_range=(0, len(lt_present)),
        style=PlotStyle.theme("ocean", base_size=11.5),
        background="white",
    )
    p.addHeatmap(
        mat,
        x_labels=[fmt_policy(c) for c in top_pols],
        y_labels=[fmt_lead_time(r) for r in lt_present],
        x_rotation="auto",
        cmap="ylgnbu" if float(np.nanmin(mat)) >= -1.0 else "rdbu",
        vmin=0.0 if float(np.nanmin(mat)) >= -1.0 else -abs_max,
        vmax=float(np.nanmax(mat)) if float(np.nanmin(mat)) >= -1.0 else abs_max,
        colorbar=True,
        colorbar_label="On-Hand Saving (%)",
        annotate="{:+.1f}%",
        cell_border="white",
        cell_thickness=1.8,
    )
    p.addTitle(f"Pareto Iso-Service On-Hand Stock Saving (%) vs. {fmt_policy(king_policy)} at q = {king_quantile:.2f}")
    return p


def make_iso_service_explorer(iso_df: pd.DataFrame) -> DataFramePlots:
    """Interactive diverging bar explorer with automatic tick rotation/margins and outside right legend."""
    df = iso_df.copy()
    if "lead_time_profile" not in df.columns:
        df["lead_time_profile"] = "overall"
    df["lead_time_label"] = df["lead_time_profile"].map(fmt_lead_time)
    df["baseline_label"] = df["king_policy"].map(fmt_policy)

    def _render(key: dict[str, Any], rows: dict[str, list[Any]]) -> Plot:
        sub = pd.DataFrame(rows).sort_values("pareto_on_hand_saving_pct", ascending=True)
        vals = sub["pareto_on_hand_saving_pct"].to_numpy(dtype=np.float64)
        pols = [fmt_policy(p) for p in sub["ddlt_policy"]]
        n = len(pols)
        x_idx = np.arange(n, dtype=np.float64)
        ylo, yhi, yticks = _safe_nice_axis(np.append(vals, 0.0), target=6, include_zero=True)

        p = Plot(
            450,
            960,
            x_range=(-0.6, max(0.6, n - 0.4)),
            y_range=(ylo, yhi),
            style=PlotStyle.theme("ocean", base_size=11.5),
            background="white",
        )
        p.addAxes(directed=False)
        p.addTicksX([(float(i), lbl) for i, lbl in enumerate(pols)], grid=False)
        p.addTicksY([(v, f"{v:+g}%") for v, _ in yticks], grid=True)

        pos = vals >= 0
        bar_px = max(18, min(40, int(620 / max(1, n))))
        if np.any(pos):
            tips_pos = [
                f"{pols[i]}: {vals[i]:+.2f}% on-hand saved at King's fill rate"
                for i in np.where(pos)[0]
            ]
            p.addBarPlot(
                x_idx[pos], vals[pos], _y=0.0, color="#0d9488", bar_width=bar_px,
                corner_radius=3, label="Inventory Reduction (+%)", tooltip=tips_pos,
            )
        if np.any(~pos):
            tips_neg = [
                f"{pols[i]}: {vals[i]:+.2f}% (higher stock required)"
                for i in np.where(~pos)[0]
            ]
            p.addBarPlot(
                x_idx[~pos], vals[~pos], _y=0.0, color="#e11d48", bar_width=bar_px,
                corner_radius=3, label="Higher Inventory (-%)", tooltip=tips_neg,
            )
        p.addHLine(0.0, color="#334155", thickness=1.4, dashed=False)
        p.addAxisLabels(None, "Pareto On-Hand Stock Saving (%)")
        p.addTitle(
            f"Iso-Service Stock Saving vs. {key['baseline_label']} (q = {float(key['king_quantile']):.2f}) · {key['lead_time_label']}"
        )
        p.addLegend(anchor="right", title="Net Effect")
        return p

    return DataFramePlots(
        df,
        keys=["lead_time_label", "baseline_label", "king_quantile"],
        x="ddlt_policy",
        y="pareto_on_hand_saving_pct",
        dropdowns=3,
        sliders=["king_quantile"],
        sort_keys=False,
        render=_render,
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
            wspace=28,
            padding=14,
            background="white",
        )
        lvls_pct = sub["level"].to_numpy(dtype=np.float64) * 100.0
        cov_pct = sub["pit_coverage"].to_numpy(dtype=np.float64) * 100.0
        lo = max(0.0, min(float(np.nanmin(lvls_pct)), float(np.nanmin(cov_pct))) - 3.0)
        hi = min(101.5, max(float(np.nanmax(lvls_pct)), float(np.nanmax(cov_pct))) + 2.0)
        _, _, c_ticks = nice_axis(lo, min(100.0, hi), target=6)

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
        xlo, xhi, xticks = _safe_nice_axis(lvls_pct, target=6)

        ax1 = fig.subplot(
            0, 1, x_range=(xlo, xhi), y_range=(glo, ghi),
            caption="Calibration Gap (Empirical PIT - Nominal, percentage points)",
        )
        ax1.addAxes(directed=False)
        ax1.addTicksX([(v, f"{v:g}%") for v, _ in xticks if v <= 100.0], grid=True)
        ax1.addTicksY([(v, f"{v:+g} pp") for v, _ in gticks], grid=True)
        ax1.addHLine(0.0, color="#64748b", thickness=1.6, dashed=True, label="Ideal Calibrated")

        for idx, mdl in enumerate(sorted(sub["model"].unique())):
            g = sub[sub["model"] == mdl].sort_values("level")
            xs = g["level"].to_numpy(dtype=np.float64) * 100.0
            ys = g["pit_coverage"].to_numpy(dtype=np.float64) * 100.0
            gp = g["gap_pp"].to_numpy(dtype=np.float64)
            color = _PALETTE[idx % len(_PALETTE)]
            lbl = fmt_model(mdl)
            tips = [
                f"{lbl} @ {x:.0f}%: PIT Cov={y:.2f}% (Gap={d:+.2f} pp)"
                for x, y, d in zip(xs, ys, gp)
            ]
            ax0.addPlot(xs, ys, color=color, thickness=2.3, marker="circle", label=lbl, tooltip=tips)
            ax1.addPlot(xs, gp, color=color, thickness=2.3, marker="circle", label=lbl, tooltip=tips)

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
            centers, dens, _y=0.0, color="#0284c7", bar_width=52,
            corner_radius=3, opacity=0.88, label="Empirical PIT Density", tooltip=tips,
        )
        if stds is not None and np.any(stds > 0):
            p.addErrorBars(centers, dens, yerr=stds, color="#0f172a", thickness=1.5, cap_size=6)
        p.addHLine(1.0, color="#dc2626", thickness=2.1, dashed=True, label="Calibrated Uniform (1.0)")
        p.addAxisLabels("Probability Integral Transform (PIT) Quantile", "Bin Density")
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
            wspace=28,
            padding=14,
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
            color = _PALETTE[idx % len(_PALETTE)]
            lbl = fmt_model(mdl)
            tips = [f"{lbl} (q={x:.2f}): Pinball WMAPE={p:.2f}%, WMAPE={w:.2f}%" for x, p, w in zip(xs, pw, wm)]
            ax0.addPlot(xs, pw, color=color, thickness=2.3, marker="circle", label=lbl, tooltip=tips)
            ax1.addPlot(xs, wm, color=color, thickness=2.3, marker="circle", label=lbl, tooltip=tips)

        ax0.addAxisLabels("Target Quantile Alpha", "Pinball WMAPE (%)")
        ax1.addAxisLabels("Target Quantile Alpha", "WMAPE (%)")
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
            wspace=28,
            padding=14,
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

            color = "#64748b" if is_kings_baseline(pol) else _PALETTE[idx % len(_PALETTE)]
            dashed = is_kings_baseline(pol) or is_hybrid_kings(pol)
            thick = 2.5 if not dashed else 1.8
            marker = "square" if is_kings_baseline(pol) else ("cross" if is_hybrid_kings(pol) else "circle")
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

    bar_px = max(20, min(44, int(600 / max(1, n))))
    p.addBarPlot(
        xs, hold, _y=0.0, color="#0d9488", bar_width=bar_px, label="Holding Cost",
        tooltip=[f"{labels[i]}: Holding = ${hold[i]:,.1f}K (Total = ${top2[i]:,.1f}K)" for i in range(n)],
    )
    p.addBarPlot(
        xs, top1, _y=hold, color="#f59e0b", bar_width=bar_px, label="Lost-Margin Cost",
        tooltip=[f"{labels[i]}: Lost Margin = ${margin[i]:,.1f}K (Total = ${top2[i]:,.1f}K)" for i in range(n)],
    )
    p.addBarPlot(
        xs, top2, _y=top1, color="#e11d48", bar_width=bar_px, label="Goodwill Shortage Penalty",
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
