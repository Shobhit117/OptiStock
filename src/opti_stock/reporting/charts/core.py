"""Core SVG charts: pipeline flow, discrete PMF, Pareto frontier, and iso-service heatmap."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from svgflow import (
    DataFramePlots,
    Figure,
    Flow,
    FlowStyle,
    Plot,
    PlotStyle,
)
from svgflow.dataframe_plots import nice_axis

from opti_stock.reporting.labels import (
    LEAD_TIME_ORDER,
    fmt_lead_time,
    fmt_model,
    fmt_policy,
    fmt_policy_family,
    is_hybrid_kings,
    is_kings_baseline,
    policy_visual_spec,
)

if TYPE_CHECKING:
    from opti_stock.distributions.discrete import DiscreteDistribution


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

def build_optistock_pipeline_flow(
    *,
    height: int | None = None,
    width: int | None = None,
    theme: str = "ocean",
) -> Flow:
    """Build an auto-layered Sugiyama DAG with labeled subgraph containers and KaTeX math."""
    style = FlowStyle.theme(theme, text_size=13.5, edge_text_size=11.5)
    dag = (
        Flow(height, width, style=style, background="white")
        if (height is not None and width is not None)
        else Flow(style=style, background="white")
    )
    dag.addDag(
        nodes=[
            {
                "id": "panel",
                "label": "Panel & Calendar\nFeatures",
                "shape": "stadium",
                "tooltip": "Lags, rolling stats, SNAP & calendar events",
            },
            {
                "id": "sbc",
                "label": "SBC Router\n$\\text{ADI}, \\text{CV}^2$",
                "shape": "diamond",
                "group": "Forecasting & Regime Routing",
                "tooltip": "Syntetos-Boylan-Croston ADI (1.32) & CV^2 (0.49) router",
            },
            {
                "id": "fcst",
                "label": "Probabilistic Models\n$f_{i,t+h}(k)$",
                "group": "Forecasting & Regime Routing",
                "tooltip": "Daily horizon PMFs for t+0 .. t+H-1 (Hurdle GLM / XGBoost)",
            },
            {
                "id": "lt",
                "label": "Lead-Time PMF\n$\\mathbb{P}(L_i = \\ell)$",
                "shape": "parallelogram",
                "group": "Stochastic DDLT Engine",
                "tooltip": "Empirical or parametric supplier lead-time distribution",
            },
            {
                "id": "ddlt",
                "label": "Numba / FFT DDLT\n$D_{i,t}^{L+R}$",
                "group": "Stochastic DDLT Engine",
                "tooltip": "Exact compound sum over stochastic lead time L + R",
            },
            {
                "id": "opt",
                "label": "Newsvendor & Policy\n$S_{i,t}^*(\\lambda_t^*)$",
                "shape": "stadium",
                "group": "Replenishment Control",
                "tooltip": "Budget-constrained shadow-price solver & steady-state simulator",
            },
        ],
        edges=[
            ("panel", "sbc", "history"),
            ("sbc", "fcst", "route"),
            ("panel", "lt", "ASN / LT"),
            ("fcst", "ddlt", "$f_{i,t+h}$"),
            ("lt", "ddlt", "$\\mathbb{P}(L_i)$"),
            ("ddlt", "opt", "$F_{D^{L+R}}$"),
        ],
        direction="LR",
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
    _, _, x_ticks = nice_axis(x_lo, x_hi, target=min(8, max(2, xs.size)), snap=False)

    style = PlotStyle.theme(theme, base_size=12)

    def _draw_pmf(ax: Plot, *, outside_legend: bool = False) -> None:
        ax.addAxes(directed=False)
        ax.addTicksX(x_ticks, grid=False)
        ax.addTicksY(y_ticks, grid=True)
        tips = [f"k = {x:g}: P(X = k) = {p:.4f}" for x, p in zip(xs, pmf)]
        ax.addBarPlot(xs, pmf, _y=0.0, bar_width="auto", corner_radius=2, label=r"PMF $\mathbb{P}(X = k)$", tooltip=tips)
        mu = float(dist.mean()) if callable(dist.mean) else float(dist.mean)
        ax.addVLine(mu, color="#dc2626", dashed=True, label=rf"$\mu = {mu:.2f}$")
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
        wspace="auto",
        padding="auto",
        align_axes=True,
        background="white",
    )
    ax0 = fig.subplot(0, 0, x_range=(x_lo, x_hi), y_range=(0.0, y_hi), caption="Probability Mass Function")
    _draw_pmf(ax0, outside_legend=False)

    ax1 = fig.subplot(0, 1, x_range=(x_lo, x_hi), y_range=(0.0, 1.05), caption="Cumulative Distribution & Quantiles")
    ax1.addAxes(directed=False)
    ax1.addTicksX(x_ticks, grid=True)
    ax1.addTicksY([(0.0, "0%"), (0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (0.95, "95%"), (1.0, "100%")], grid=True)
    cdf_tips = [f"k = {x:g}: F(k) = {c:.4f}" for x, c in zip(xs, cdf)]
    ax1.addPlot(xs, cdf, step="post", thickness=2.4, label=r"Step CDF $F(k)$", tooltip=cdf_tips)
    for sl_color, q in zip(("#d97706", "#059669", "#7c3aed"), service_levels):
        if 0.0 < q < 1.0:
            q_val = float(np.asarray(dist.quantile(q)).ravel()[0])
            ax1.addHLine(q, color=sl_color, dashed=True, thickness=1.3)
            ax1.addVLine(q_val, color=sl_color, dashed=True, thickness=1.3, label=rf"$q_{{{int(round(q * 100))}\%}} = {q_val:g}$")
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
        wspace="auto",
        padding="auto",
        align_axes=True,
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

        color, dashed, thick, marker = policy_visual_spec(pol, idx)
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
        description=r"Points along each curve trace target quantiles $\alpha \in \{0.80, 0.85, 0.90, 0.95, 0.99\}$. Hover, click, or double-click legend entries below to highlight, toggle, or solo policies.",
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
    p.addTitle(
        rf"Pareto Iso-Service On-Hand Stock Saving (%) vs. {fmt_policy(king_policy)} ($\alpha = {king_quantile:.2f}$)"
    )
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
        if np.any(pos):
            tips_pos = [
                f"{pols[i]}: {vals[i]:+.2f}% on-hand saved at King's fill rate"
                for i in np.where(pos)[0]
            ]
            p.addBarPlot(
                x_idx[pos], vals[pos], _y=0.0, color="#0d9488", bar_width="auto",
                corner_radius=3, label="Inventory Reduction (+%)", tooltip=tips_pos,
            )
        if np.any(~pos):
            tips_neg = [
                f"{pols[i]}: {vals[i]:+.2f}% (higher stock required)"
                for i in np.where(~pos)[0]
            ]
            p.addBarPlot(
                x_idx[~pos], vals[~pos], _y=0.0, color="#e11d48", bar_width="auto",
                corner_radius=3, label="Higher Inventory (-%)", tooltip=tips_neg,
            )
        p.addHLine(0.0, color="#334155", thickness=1.4, dashed=False)
        p.addAxisLabels(None, "Pareto On-Hand Stock Saving (%)")
        p.addTitle(
            rf"Iso-Service Stock Saving vs. {key['baseline_label']} ($\alpha = {float(key['king_quantile']):.2f}$) · {key['lead_time_label']}"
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
