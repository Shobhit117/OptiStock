"""Unified M5 benchmark suite HTML report and presentation builder (`build_m5_suite_report`)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from svgflow import DataFramePlots, HtmlReport, PlotStyle, Presentation

from opti_stock.reporting.builders.common import (
    EQ_CONSTRAINED_NEWSVENDOR,
    EQ_DDLT_CONVOLUTION,
    EQ_DISCRETE_PIT_CRPS,
    EQ_KINGS_FORMULA,
    _PIT_TABLE_FORMATS,
    _merge_csvs,
    _read_optional,
    summarize_backlog_vs_lost_sales_iso,
    summarize_holding_horizon_ablation,
    summarize_kings_vs_ddlt_leaderboard,
    summarize_newsvendor_leaderboard,
    summarize_pit_leaderboard,
)
from opti_stock.reporting.charts import (
    _safe_nice_axis,
    build_iso_service_heatmap,
    build_newsvendor_savings_ecdf,
    build_newsvendor_savings_heatmap,
    build_newsvendor_savings_raincloud,
    build_optistock_pipeline_flow,
    build_pareto_frontier_figure,
    build_stacked_cost_plot,
    expand_policy_views,
    make_calibration_explorer,
    make_iso_service_explorer,
    make_newsvendor_budget_explorer,
    make_newsvendor_sbc_regime_explorer,
    make_newsvendor_stacked_cost_explorer,
    make_pareto_frontier_explorer,
    make_pit_histogram_explorer,
    make_wmape_explorer,
)
from opti_stock.reporting.labels import (
    REFERENCES,
    fmt_lead_time,
    fmt_model,
    fmt_policy,
    fmt_policy_family,
    is_kings_baseline,
    policy_visual_spec,
)

logger = logging.getLogger(__name__)


def build_m5_suite_report(
    root_output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
    export_pdf: bool = False,
) -> tuple[Path, Path | None]:
    """Build the unified M5 Benchmark Suite interactive report (`m5_report.html`) and slide deck (`m5_slides.html`)."""
    root = Path(root_output_dir)
    r_dest = Path(report_path) if report_path else root / "m5_report.html"
    s_dest = Path(slides_path) if slides_path else (root / "m5_slides.html" if generate_slides else None)

    kd_dir = next(
        (
            root / d
            for d in (
                "experiments_inventory_policies_warmup14_xgb_router",
                "experiments_inventory_policies_warmup14_xgb",
                "experiments_inventory_policies_warmup14",
                "experiments_kings_vs_ddlt",
            )
            if (root / d / "kings_vs_ddlt_summary.csv").exists()
        ),
        None,
    )
    nv_dir = next(
        (
            root / d
            for d in (
                "experiments_newsvendor_cost_exposure_h",
                "experiments_newsvendor_cost_xgb_router",
                "experiments_newsvendor_cost",
            )
            if (root / d / "newsvendor_cost_summary.csv").exists()
        ),
        None,
    )
    nv_rev_dir = (
        root / "experiments_newsvendor_cost_xgb_router"
        if (
            nv_dir is not None
            and nv_dir.name == "experiments_newsvendor_cost_exposure_h"
            and (root / "experiments_newsvendor_cost_xgb_router" / "newsvendor_cost_summary.csv").exists()
        )
        else None
    )
    kd_bl_dir = (
        root / "experiments_inventory_policies_warmup14_backlog"
        if (root / "experiments_inventory_policies_warmup14_backlog" / "kings_vs_ddlt_summary.csv").exists()
        else None
    )

    kd = pd.read_csv(kd_dir / "kings_vs_ddlt_summary.csv") if kd_dir else None
    iso = _read_optional(kd_dir / "kings_vs_ddlt_iso_service.csv") if kd_dir else None
    kd_bl = pd.read_csv(kd_bl_dir / "kings_vs_ddlt_summary.csv") if kd_bl_dir else None
    iso_bl = _read_optional(kd_bl_dir / "kings_vs_ddlt_iso_service.csv") if kd_bl_dir else None
    nv = pd.read_csv(nv_dir / "newsvendor_cost_summary.csv") if nv_dir else None
    nv_rev = pd.read_csv(nv_rev_dir / "newsvendor_cost_summary.csv") if nv_rev_dir else None
    nv_reg = _read_optional(nv_dir / "newsvendor_cost_by_regime.csv") if nv_dir else None

    ddlt_sum = _merge_csvs(
        [
            root / "experiments_lead_time/ddlt_pit_summary.csv",
            root / "experiments_multistore_v2/ddlt_pit_summary.csv",
            root / "experiments_xgb_count_100sku/ddlt_pit_summary.csv",
        ],
        ["lead_time_profile", "model", "group"],
    )
    ddlt_cov = _merge_csvs(
        [
            root / "experiments_lead_time/ddlt_pit_coverage.csv",
            root / "experiments_xgb_count_100sku/ddlt_pit_coverage.csv",
        ],
        ["lead_time_profile", "model", "group", "level"],
    )
    ddlt_hist = _merge_csvs(
        [
            root / "experiments_lead_time/ddlt_pit_histogram.csv",
            root / "experiments_xgb_count_100sku/ddlt_pit_histogram.csv",
        ],
        ["lead_time_profile", "model", "group", "bin"],
    )
    wmape = _merge_csvs(
        [
            root / "experiments_multistore_v2/quantile_wmape_summary.csv",
            root / "experiments_xgb_count_100sku/quantile_wmape_summary.csv",
        ],
        ["model", "target", "quantile"],
    )

    report = HtmlReport(
        "OptiStock — M5 Probabilistic Inventory & Newsvendor Benchmark",
        description="End-to-end calibration, steady-state Pareto service frontiers, and constrained multi-product newsvendor economics across 9,147 M5 retail SKUs.",
        footer="Generated automatically by OptiStock + SvgFlow",
        theme="ocean",
        max_width="wide",
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    report.addTab(None, name="Executive Summary")
    report.addSection("System Architecture & Mathematical Formulation", label="sec:exec")

    nv_lead, n_cells = summarize_newsvendor_leaderboard(nv) if nv is not None else (None, 0)
    kd_lead = summarize_kings_vs_ddlt_leaderboard(kd, iso, target_q=0.95) if kd is not None else None
    nv_hm = build_newsvendor_savings_heatmap(nv) if nv is not None else None
    nv_raincloud = build_newsvendor_savings_raincloud(nv) if nv is not None else None
    nv_ecdf = build_newsvendor_savings_ecdf(nv) if nv is not None else None
    iso_hm = build_iso_service_heatmap(iso) if iso is not None else None

    suite_kpis: list[tuple[str, str, str, str]] = [
        ("9,147", "M5 Retail SKUs", r"Across $\text{CA}, \text{TX}, \text{WI}$ stores", "accent"),
    ]
    if nv_lead is not None:
        w_pol = str(nv_lead.iloc[0]["Policy"])
        w_sav = float(nv_lead.iloc[0]["Vs. King's Ceil"])
        w_wins = int(nv_lead.iloc[0][f"Cells Won (/{n_cells})"])
        suite_kpis.append((f"{w_sav:+.2f}%", "Mean Cost Saving", f"{w_pol} vs. King's Ceil", "positive"))
        suite_kpis.append((f"{w_wins} / {n_cells}", "Regime Cells Won", r"Dual shadow price $\lambda_t^* \ge 0$", "positive"))
    if kd_lead is not None and "Iso-Service Stock Saving" in kd_lead.columns and kd_lead["Iso-Service Stock Saving"].notna().any():
        best_iso = float(kd_lead["Iso-Service Stock Saving"].max())
        suite_kpis.append((f"{best_iso:+.1f}%", "Iso-Service Stock Saved", r"Matched fill rate at $\alpha = 0.95$", "positive"))
    report.addKpis(suite_kpis)

    exec_paragraphs = [
        "OptiStock unifies discrete count and multi-quantile demand forecasting, Syntetos-Boylan-Croston (SBC) "
        r"demand-regime routing ($\text{ADI} \gtrless 1.32$, $\text{CV}^2 \gtrless 0.49$) {cite:syntetos2005}, "
        "exact Numba/FFT Demand-During-Lead-Time (DDLT) discrete convolution ({ref:eq:suite-ddlt}), and "
        "exposure-horizon-aligned Lagrangian multi-product newsvendor optimization ({ref:eq:suite-nv}, {ref:fig:arch}) {cite:huh2009}.",
    ]
    if nv_lead is not None and kd_lead is not None:
        w_pol = str(nv_lead.iloc[0]["Policy"])
        w_sav = float(nv_lead.iloc[0]["Vs. King's Ceil"])
        w_wins = int(nv_lead.iloc[0][f"Cells Won (/{n_cells})"])
        exec_paragraphs.append(
            f"Across {n_cells} exposure-aligned operational regime cells (7 stochastic lead-time profiles x 5 economic "
            f"scenarios x 4 working-capital budgets $B_t$), all six exact DDLT policies outrank hybrid and Gaussian "
            f"King's baselines ({{ref:tbl:suite-nv}}), with {w_pol} achieving the lowest pooled operational cost "
            f"({w_sav:+.2f}% mean cost savings vs. King's Formula {{cite:king2011, silver2017}} and {w_wins}/{n_cells} "
            f"cell wins). Steady-state service frontiers under both lost sales and backordering at $\\alpha = 0.95$ "
            f"are summarized in {{ref:tbl:suite-kd}} and explored interactively in {{ref:fig:suite-pareto}}."
        )
    report.addText(exec_paragraphs)

    report.addEquation(
        [EQ_DDLT_CONVOLUTION, EQ_KINGS_FORMULA],
        caption=r"Exact compound discrete lead-time demand PMF $\mathbb{P}(D_{i,t}^{L+R} = k)$ vs. Gaussian King's Formula safety-stock approximation $S_{\text{King}}(\alpha)$.",
        label="eq:suite-ddlt",
    )
    report.addEquation(
        EQ_CONSTRAINED_NEWSVENDOR,
        caption=r"Multi-product working-capital-constrained newsvendor KKT optimality with dual shadow price $\lambda_t^* \ge 0$ and budget $B_t$.",
        label="eq:suite-nv",
    )

    report.addFigure(
        build_optistock_pipeline_flow(),
        caption="OptiStock end-to-end probabilistic forecasting, discrete lead-time convolution, and replenishment optimization pipeline.",
        label="fig:arch",
        full_width=True,
    )

    if nv_lead is not None:
        wins_col = f"Cells Won (/{n_cells})"
        nv_formats = {
            "Pooled Op. Cost": "${:,.0f}",
            "Holding Cost": "${:,.0f}",
            "Underage Cost": "${:,.0f}",
            "Vs. King's Ceil": "{:+.2f}%",
            "Mean Fill Rate": "{:.2%}",
            "Avg. On-Hand": "{:.2f}",
            wins_col: "{:d}",
        }
        report.addSection(f"Multi-Product Newsvendor Cost Leaderboard ({n_cells} Regime Cells)", label="sec:suite-nv")
        report.addTable(
            nv_lead,
            caption=f"Pooled operational cost leaderboard across all {n_cells} (lead-time x scenario x budget $B_t$) cells (9,147 SKUs).",
            label="tbl:suite-nv",
            lines="booktabs",
            formats=nv_formats,
            bold_rows=[0],
        )
        if nv_hm is not None:
            report.addFigure(
                nv_hm,
                caption="Mean operational cost reduction (%) of the best DDLT policy vs. King's Newsvendor Ceiling across all 35 (lead-time x economic scenario) pairs.",
                label="fig:suite-nv-hm",
                full_width=True,
            )
        if nv_raincloud is not None or nv_ecdf is not None:
            report.addSubsection("Cell-Level Savings Distribution & Stochastic Dominance")
            if nv_raincloud is not None:
                report.addFigure(
                    nv_raincloud,
                    caption=f"Half-violin raincloud distribution of per-cell operational cost savings (%) vs. King's Ceil across all {n_cells} regime cells.",
                    label="fig:suite-nv-raincloud",
                    full_width=True,
                )
            if nv_ecdf is not None:
                report.addFigure(
                    nv_ecdf,
                    caption=r"Complementary ECDF $\mathbb{P}(\text{Saving} > x)$ across all regime cells — curves further up and right stochastically dominate.",
                    label="fig:suite-nv-ecdf",
                    full_width=True,
                )
        if nv is not None and nv_rev is not None:
            hh_tbl = summarize_holding_horizon_ablation(nv, nv_rev)
            report.addSection(r"Holding-Horizon Alignment Ablation: Exposure $h(\mathbb{E}[L]+R)$ vs. Review $h R$", label="sec:suite-hh")
            report.addText([
                r"Aligning the newsvendor overage cost with the full $(\mathbb{E}[L_i]+R)$-period lost-sales protection "
                r"window {cite:huh2009} eliminates unconstrained over-buffering on multi-day lead times, reducing "
                r"unconstrained portfolio cost by **19%–25%** and lifting all six exact DDLT policies into **Ranks #1–#6** ({ref:tbl:suite-hh})."
            ])
            report.addTable(
                hh_tbl,
                caption=r"Effect of lost-sales exposure holding alignment $h_i(\mathbb{E}[L_i]+R)$ (E11) vs. single-review holding $h_i R$ (E8/E9) across identical simulator costs (140 cells, 9,147 SKUs).",
                label="tbl:suite-hh",
                lines="booktabs",
                bold_rows=[0],
                formats={
                    "Rank (Exposure)": "{:d}",
                    "Exposure Cost h(E[L]+R)": "${:,.0f}",
                    "Wins (Exposure)": "{:d}",
                    "Unconstr. Cost (Exposure)": "${:,.0f}",
                    "Rank (h·R)": "{:d}",
                    "Review Cost (h·R)": "${:,.0f}",
                    "Wins (h·R)": "{:d}",
                    "Delta %": "{:+.2f}%",
                },
            )

    if kd_lead is not None:
        kd_formats = {
            "Fill Rate": "{:.2%}",
            "Cycle SL": "{:.2%}",
            "Avg. On-Hand": "{:.2f}",
            "Total Lost Sales": "{:,d}",
            "Iso-Service Stock Saving": "{:+.2f}%",
        }
        report.addSection(r"Steady-State Replenishment Simulation Leaderboard ($\alpha = 0.95$)", label="sec:suite-kd")
        report.addTable(
            kd_lead,
            caption=r"Pooled 7-profile steady-state service & inventory efficiency at target quantile $\alpha = 0.95$ (14-day warmup, 9,147 SKUs).",
            label="tbl:suite-kd",
            lines="booktabs",
            bold_rows=[0],
            formats={k: v for k, v in kd_formats.items() if k in kd_lead.columns},
        )
        if iso_hm is not None:
            report.addFigure(
                iso_hm,
                caption=r"Pareto iso-service on-hand inventory reduction (%) at King's Ceiling $\alpha = 0.95$ realized fill rate.",
                label="fig:suite-iso-hm",
                full_width=True,
            )
        if iso_bl is not None and iso is not None and not iso_bl.empty and not iso.empty:
            bl_cmp = summarize_backlog_vs_lost_sales_iso(iso_bl, iso, target_q=0.95)
            report.addSection("Backordering vs. Lost-Sales Pareto Efficiency (E10 vs. E6/E7)", label="sec:suite-bl")
            report.addTable(
                bl_cmp,
                caption=r"Iso-service on-hand inventory reduction (%) vs. King's Ceiling at $\alpha = 0.95$ under exact backordering (`allow_backlog=True`, Type-2 immediate fill rate) vs. lost sales (`allow_backlog=False`).",
                label="tbl:suite-bl",
                lines="booktabs",
                bold_rows=[0],
                formats={
                    "Backorder Mean Saving": "{:+.2f}%",
                    "Lost-Sales Mean Saving": "{:+.2f}%",
                    "Lift (pp)": "{:+.2f} pp",
                    "Bimodal Disrupted (Backorder)": "{:+.2f}%",
                    "Bimodal Disrupted (Lost Sales)": "{:+.2f}%",
                },
            )

    if ddlt_sum is not None and not ddlt_sum.empty:
        report.addSection("Convolved Lead-Time Demand (DDLT) Calibration Leaderboard", label="sec:suite-pit")
        report.addTable(
            summarize_pit_leaderboard(ddlt_sum),
            caption="Discrete PIT uniformity {cite:czado2009} and CRPS {cite:gneiting2007} across convolved lead-time distributions.",
            label="tbl:suite-pit",
            lines="booktabs",
            bold_rows=[0],
            formats=_PIT_TABLE_FORMATS,
        )

    # Interactive Explorer Tabs
    if kd is not None:
        report.addTab(
            make_pareto_frontier_explorer(kd),
            name="Lost-Sales Frontiers",
            caption="Multi-policy Fill Rate & Cycle Service Level vs. On-Hand Stock efficiency frontiers (lost sales).",
            label="fig:suite-pareto",
        )
    if kd_bl is not None:
        report.addTab(
            make_pareto_frontier_explorer(kd_bl),
            name="Backorder Frontiers",
            caption="Type-2 Immediate Fill Rate & Cycle Service Level vs. On-Hand Stock frontiers under backordering (allow_backlog=True).",
            label="fig:suite-pareto-bl",
        )
    if iso is not None and not iso.empty:
        report.addTab(
            make_iso_service_explorer(iso),
            name="Iso-Service Savings",
            caption="Pareto on-hand inventory reduction (%) vs. King's Formula across target quantiles.",
            label="fig:suite-iso",
        )
    if nv is not None:
        report.addTab(
            make_newsvendor_budget_explorer(nv),
            name="Newsvendor vs. Budget",
            caption="Total operational cost ($K) and savings (%) across working-capital budget regimes.",
            label="fig:suite-nv-bud",
        )
        report.addTab(
            make_newsvendor_stacked_cost_explorer(nv),
            name="Stacked Cost Breakdown",
            caption="Holding, lost-margin, and shortage penalty cost decomposition across policies.",
            label="fig:suite-nv-stack",
        )
    if nv_reg is not None and not nv_reg.empty:
        report.addTab(
            make_newsvendor_sbc_regime_explorer(nv_reg),
            name="SBC Demand Regimes",
            caption="Operational cost decomposition across Smooth, Erratic, Intermittent, and Lumpy SKUs.",
            label="fig:suite-sbc",
        )
    if ddlt_cov is not None and not ddlt_cov.empty:
        report.addTab(
            make_calibration_explorer(ddlt_cov, prefix="DDLT"),
            name="DDLT Calibration",
            caption="Multi-model discrete PIT reliability curves and calibration gaps.",
            label="fig:suite-cal",
        )
    if ddlt_hist is not None and not ddlt_hist.empty:
        report.addTab(
            make_pit_histogram_explorer(ddlt_hist, prefix="DDLT"),
            name="PIT Histograms",
            caption=r"Discrete PIT decile histograms against the $\mathcal{U}(0, 1)$ density $= 1.0$ benchmark.",
            label="fig:suite-pit",
        )
    if wmape is not None and not wmape.empty:
        report.addTab(
            make_wmape_explorer(wmape),
            name="Forecast Accuracy",
            caption=r"Pinball WMAPE and point quantile WMAPE across $\alpha \in [0.05, 0.99]$.",
            label="fig:suite-wmape",
        )

    r_dest.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(r_dest))
    if export_pdf:
        report.export(str(r_dest.with_suffix(".pdf")))

    # Build Executive Beamer-style Presentation Slide Deck with KaTeX Formulation Slides
    if s_dest is not None:
        deck = Presentation(
            "OptiStock: M5 Probabilistic Inventory Benchmark",
            subtitle=r"SBC-Routed Count Forecasting, Discrete Convolution ($D_t^{L+R}$) & Constrained Newsvendor Control",
            theme="ocean",
            footer="OptiStock · M5 Benchmark Suite (9,147 SKUs)",
            numbering="flat",
            references=REFERENCES,
        )
        deck.addTitleSlide(
            meta=r"9,147 M5 Retail SKUs · 7 Stochastic Lead-Time Profiles · 140 Newsvendor Regime Cells ($\lambda_t^* \ge 0$)",
            notes=["Press P for Presenter Console, L for Laser Pointer, G for Slide Grid."],
        )
        deck.addTocSlide("Executive Outline")

        # Section 1: Architecture & Mathematical Formulation
        deck.addSection("Architecture & Mathematical Formulation")
        s_arch = deck.addSlide(
            "End-to-End Probabilistic Replenishment Pipeline",
            subtitle="Replacing Gaussian lead-time approximations with exact discrete PMF algebra",
            rows=1,
            cols=2,
            width_ratios=[1.0, 1.45],
            notes=[
                r"Highlight how SBC regime routing dispatches smooth/erratic vs. intermittent/lumpy SKUs at ADI = 1.32, CV^2 = 0.49.",
                "Numba/FFT convolution propagates exact discrete zero-inflation and tail skewness over stochastic lead times.",
            ],
        )
        s_arch.addBullets(
            [
                r"SBC regime classification {cite:syntetos2005} routes SKUs by $\text{ADI}$ & $\text{CV}^2$",
                ("Exact discrete DDLT algebra:", [
                    r"Compound sum over stochastic supplier lead time $\mathbb{P}(L_i = \ell)$",
                    "Preserves zero mass & heavy right tails unlike King's Formula {cite:king2011}",
                ]),
                r"Dual shadow-price solver ($\lambda_t^* \ge 0$) allocates daily budgets $B_t$ across 9,147 SKUs {cite:silver2017}",
            ],
            row=0,
            col=0,
            title="Core Innovations",
            card=True,
        )
        s_arch.placeCanvas(build_optistock_pipeline_flow(), row=0, col=1, caption="OptiStock Replenishment DAG", label="fig:d-arch")

        s_math = deck.addSlide(
            "Mathematical Formulation: DDLT & Dual Newsvendor",
            subtitle=r"Exact compound PMF convolution vs. King's Formula and KKT budget allocation",
            rows=2,
            cols=2,
            width_ratios=[0.95, 1.45],
        )
        s_math.addBullets(
            [
                r"King's Formula assumes Gaussian errors $\Phi^{-1}(\alpha)\sigma_{\text{King}}$",
                r"DDLT convolves daily PMFs $f_{i,t+h}$ via radix-2 FFT / Numba kernels",
                r"Shadow price $\lambda_t^* \ge 0$ shrinks critical fractiles proportionally to unit cost $c_i$",
            ],
            row=0,
            col=0,
            rowspan=2,
            title="Key Equations",
            card=True,
        )
        s_math.addEquation(
            [EQ_DDLT_CONVOLUTION, EQ_KINGS_FORMULA],
            row=0,
            col=1,
            title="1. Compound Lead-Time Demand vs. King's Formula",
            card=True,
        )
        s_math.addEquation(
            EQ_CONSTRAINED_NEWSVENDOR,
            row=1,
            col=1,
            title=r"2. Working-Capital-Constrained Multi-Product Newsvendor ($B_t$)",
            card=True,
        )

        # Section 2: Service vs Stock Frontier
        if kd is not None and kd_lead is not None:
            deck.addSection("Service-vs-Stock Efficiency Frontiers")
            s_front = deck.addSlide(
                "Pareto Frontier: Bimodal Disrupted Lead Times",
                subtitle=r"Higher realized fill rate across $\alpha \in [0.80, 0.99]$ with lower on-hand stock",
                rows=1,
                cols=2,
                width_ratios=[1.25, 1.05],
                notes=["Compare solid DDLT curves (upper-left) against dashed King's Formula baselines (lower-right)."],
            )
            focus_lt = "bimodal_disrupted" if "bimodal_disrupted" in set(kd["lead_time_profile"]) else kd["lead_time_profile"].iloc[0]
            sub_kd = kd[
                (kd["lead_time_profile"] == focus_lt)
                & kd["policy"].isin([
                    "kings_trailing_ceil",
                    "kings_trailing_round",
                    "fcst_kings_xgb_count_hurdle_round",
                    "ddlt_glm_hurdle_round",
                    "ddlt_xgboost_round",
                    "ddlt_xgb_count_hurdle_round",
                ])
            ]
            xlo, xhi, xticks = _safe_nice_axis(sub_kd["avg_on_hand"].to_numpy(), target=5)
            ylo, yhi, yticks = _safe_nice_axis(sub_kd["fill_rate"].to_numpy() * 100.0, target=5)
            ax = s_front.subplot(
                0, 0, x_range=(xlo, xhi), y_range=(ylo, min(100.2, yhi)),
                style=PlotStyle.theme("ocean", base_size=11),
                caption=f"Fill Rate vs. On-Hand Stock ({fmt_lead_time(focus_lt)})",
                label="fig:d-pareto",
            )
            ax.addAxes(directed=False)
            ax.addTicksX(xticks, grid=True)
            ax.addTicksY([(v, f"{v:g}%") for v, _ in yticks if v <= 100.0], grid=True)
            for idx, pol in enumerate(sorted(sub_kd["policy"].unique(), key=lambda p: (0 if is_kings_baseline(p) else 1, p))):
                g = sub_kd[sub_kd["policy"] == pol].sort_values("target_quantile")
                color, dashed, thick, marker = policy_visual_spec(pol, idx)
                xs = g["avg_on_hand"].to_numpy(dtype=np.float64)
                ys = g["fill_rate"].to_numpy(dtype=np.float64) * 100.0
                ax.addPlot(
                    xs, ys, color=color, thickness=thick,
                    dashed=dashed, marker=marker, label=fmt_policy(pol),
                )
            ax.addAxisLabels("Avg. On-Hand Stock (units)", "Fill Rate (%)")
            ax.addLegend(anchor="bottom", columns=2, text_size=9.5)

            kd_cols = [c for c in ("Policy", "Fill Rate", "Avg. On-Hand", "Iso-Service Stock Saving") if c in kd_lead.columns]
            s_front.addTable(
                kd_lead[kd_cols].head(8),
                row=0,
                col=1,
                lines="booktabs",
                formats={
                    "Fill Rate": "{:.2%}",
                    "Avg. On-Hand": "{:.2f}",
                    "Iso-Service Stock Saving": "{:+.1f}%",
                },
                caption="7-profile pooled leaderboard at q = 0.95.",
                label="tbl:d-kd",
                card=True,
            )

            if iso_hm is not None:
                deck.addSlide("Iso-Service Inventory Savings Across All 7 Lead-Time Profiles", canvas=iso_hm)

        # Section 3: Newsvendor Economics
        if nv is not None and nv_lead is not None:
            deck.addSection("Multi-Product Newsvendor Economics")
            wins_col = f"Cells Won (/{n_cells})"
            w_pol = str(nv_lead.iloc[0]["Policy"])
            w_sav = float(nv_lead.iloc[0]["Vs. King's Ceil"])
            w_wins = int(nv_lead.iloc[0][wins_col])

            s_nv = deck.addSlide(
                f"Pooled Newsvendor Leaderboard ({n_cells} Regime Cells)",
                subtitle=f"{w_pol} cuts total operational cost and wins {w_wins}/{n_cells} operational cells",
                rows=1,
                cols=2,
                width_ratios=[1.5, 0.9],
            )
            s_nv.addTable(
                nv_lead[["Policy", "Pooled Op. Cost", "Vs. King's Ceil", "Mean Fill Rate", wins_col]],
                row=0,
                col=0,
                lines="booktabs",
                formats={
                    "Pooled Op. Cost": "${:,.0f}",
                    "Vs. King's Ceil": "{:+.2f}%",
                    "Mean Fill Rate": "{:.2%}",
                    wins_col: "{:d}",
                },
                caption=f"9,147-SKU pooled operational cost across {n_cells} cells.",
                label="tbl:d-nv",
                card=True,
            )
            s_nv.addTextBox(
                f"{w_sav:+.2f}% Cost Reduction\n{w_pol}\n"
                f"wins {w_wins} of {n_cells} cells under dual $\\lambda_t^* \\ge 0$ ({{ref:tbl:d-nv}}).",
                row=0,
                col=1,
                title="Headline Economic Gain",
                card=True,
                align="center",
                valign="center",
            )

            if nv_hm is not None:
                deck.addSlide("DDLT Operational Cost Savings Heatmap (7 Lead Times x 5 Scenarios)", canvas=nv_hm)
            if nv_raincloud is not None:
                deck.addSlide("Cell-Level Cost Savings Distribution Across All Regime Cells", canvas=nv_raincloud)
            if nv_ecdf is not None:
                deck.addSlide("Stochastic Dominance: Complementary ECDF of Regime-Cell Savings", canvas=nv_ecdf)

            if nv_rev is not None:
                hh_slide_tbl = summarize_holding_horizon_ablation(nv, nv_rev)
                s_hh = deck.addSlide(
                    r"Decision Co-Design: Exposure $h(\mathbb{E}[L]+R)$ vs. Review $h R$",
                    subtitle="Aligning lost-sales holding horizon places all 6 DDLT policies in Ranks #1–#6 (132/140 wins)",
                    rows=1,
                    cols=2,
                    width_ratios=[1.55, 0.85],
                )
                s_hh.addTable(
                    hh_slide_tbl[
                        [
                            "Policy",
                            "Rank (Exposure)",
                            "Exposure Cost h(E[L]+R)",
                            "Wins (Exposure)",
                            "Rank (h·R)",
                            "Review Cost (h·R)",
                            "Delta %",
                        ]
                    ],
                    row=0,
                    col=0,
                    lines="booktabs",
                    formats={
                        "Rank (Exposure)": "{:d}",
                        "Exposure Cost h(E[L]+R)": "${:,.0f}",
                        "Wins (Exposure)": "{:d}",
                        "Rank (h·R)": "{:d}",
                        "Review Cost (h·R)": "${:,.0f}",
                        "Delta %": "{:+.2f}%",
                    },
                    caption="140-cell leaderboard shift under Huh et al. (2009) exposure holding {cite:huh2009}.",
                    label="tbl:d-hh",
                    card=True,
                )
                s_hh.addBullets(
                    [
                        r"Single-review $h_i R$ under-weighted holding cost up to $8\times$ on long lead times",
                        r"Exposure $h_i(\mathbb{E}[L_i]+R)$ cuts unconstrained cost by $19\%\text{--}25\%$ ({ref:tbl:d-hh})",
                        "Lifts DDLT Hurdle GLM (Round) from Rank #8 to Rank #1 (-$3.73M)",
                        "Restores strict convex cost monotonicity as budgets tighten",
                    ],
                    row=0,
                    col=1,
                    title="Why Co-Design Matters",
                    card=True,
                )

            sub_stack = nv[
                (nv["economic_scenario"] == "retail_realistic")
                & (nv["lead_time_profile"] == "bimodal_disrupted")
                & (nv["budget_regime"] == "tightness_80pct")
            ]
            if not sub_stack.empty:
                st_plot = build_stacked_cost_plot(
                    sub_stack,
                    title="Cost Decomposition: Retail Realistic · Bimodal Disrupted (80% Budget Cap)",
                    height=500,
                    width=1060,
                )
                deck.addSlide("Operational Cost Decomposition Under Tight Working Capital", canvas=st_plot)

        deck.save(str(s_dest))
        if export_pdf:
            deck.export(str(s_dest.with_suffix(".pdf")), backend="playwright")

    return r_dest, s_dest
