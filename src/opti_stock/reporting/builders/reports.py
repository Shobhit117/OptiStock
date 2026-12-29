"""Forecast, inventory policy, newsvendor, and end-to-end pipeline HTML report & slide builders."""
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
    _read_optional,
    summarize_backlog_vs_lost_sales_iso,
    summarize_holding_horizon_ablation,
    summarize_kings_vs_ddlt_leaderboard,
    summarize_newsvendor_leaderboard,
    summarize_pit_leaderboard,
)
from opti_stock.reporting.builders.m5_suite import build_m5_suite_report
from opti_stock.reporting.charts import (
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


def build_forecast_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
    export_pdf: bool = False,
) -> tuple[Path, Path | None]:
    """Generate HtmlReport and optional Presentation deck for `run_m5_experiments.py` outputs."""
    out = Path(output_dir)
    r_dest = Path(report_path) if report_path else out / "forecast_report.html"
    s_dest = Path(slides_path) if slides_path else (out / "forecast_slides.html" if generate_slides else None)

    wmape = _read_optional(out / "quantile_wmape_summary.csv")
    wspl = _read_optional(out / "wspl_summary.csv")
    fpit_sum = _read_optional(out / "forecast_pit_summary.csv")
    fpit_cov = _read_optional(out / "forecast_pit_coverage.csv")
    fpit_hist = _read_optional(out / "forecast_pit_histogram.csv")
    ddlt_sum = _read_optional(out / "ddlt_pit_summary.csv")
    ddlt_cov = _read_optional(out / "ddlt_pit_coverage.csv")
    ddlt_hist = _read_optional(out / "ddlt_pit_histogram.csv")
    timings = _read_optional(out / "model_timings_summary.csv")

    report = HtmlReport(
        f"OptiStock Forecast & Calibration Report ({out.name})",
        description="Multi-quantile WMAPE, strictly proper scoring rules (CRPS, WSPL), and discrete PIT calibration.",
        footer="Generated automatically by OptiStock + SvgFlow",
        theme="ocean",
        max_width="wide",
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    report.addTab(None, name="Executive Summary")
    report.addSection("Architecture & Proper Scoring Framework", label="sec:fcst-ov")

    lead_pit = summarize_pit_leaderboard(ddlt_sum if (ddlt_sum is not None and not ddlt_sum.empty) else fpit_sum) if (
        (ddlt_sum is not None and not ddlt_sum.empty) or (fpit_sum is not None and not fpit_sum.empty)
    ) else None
    if lead_pit is not None and not lead_pit.empty:
        best_m = str(lead_pit.iloc[0]["Model"])
        best_crps = float(lead_pit.iloc[0]["CRPS"])
        best_mae = float(lead_pit.iloc[0]["PIT MAE"])
        report.addKpis([
            (str(len(lead_pit)), "Evaluated Forecasters", "Count & multi-quantile models", "accent"),
            (f"{best_crps:.4f}", "Best CRPS", best_m, "positive"),
            (f"{best_mae:.4f}", "Lowest PIT MAE", r"Deviation from $\mathcal{U}(0, 1)$", "positive"),
        ])

    refs_prose: list[str] = []
    if fpit_sum is not None and not fpit_sum.empty:
        refs_prose.append("daily probabilistic forecast calibration in {ref:tbl:fpit}")
    if ddlt_sum is not None and not ddlt_sum.empty:
        refs_prose.append("lead-time-convolved DDLT calibration in {ref:tbl:ddlt-pit}")
    if wspl is not None and not wspl.empty:
        refs_prose.append("SBC regime-stratified WSPL in {ref:tbl:wspl}")

    report.addText([
        "This report evaluates discrete count and quantile forecasters via the non-randomized discrete "
        "Probability Integral Transform (PIT) {cite:czado2009} and the Continuous Ranked Probability Score (CRPS) "
        "{cite:gneiting2007} defined in {ref:eq:fcst-pit}"
        + (f", summarizing {', '.join(refs_prose)}." if refs_prose else "."),
        "Syntetos-Boylan-Croston (SBC) demand-regime routing {cite:syntetos2005} partitions series by Average "
        r"Demand Interval ($\text{ADI} \gtrless 1.32$) and squared coefficient of variation ($\text{CV}^2 \gtrless 0.49$) "
        "before propagating daily PMFs $f_{i,t+h}$ through the DDLT convolution pipeline ({ref:fig:pipe}).",
    ])
    report.addEquation(
        [EQ_DISCRETE_PIT_CRPS, EQ_DDLT_CONVOLUTION],
        caption=r"Non-randomized discrete PIT $\bar{F}_{\text{PIT}}(u)$, discrete CRPS, and compound lead-time convolution over stochastic $L_i + R$.",
        label="eq:fcst-pit",
    )
    report.addFigure(
        build_optistock_pipeline_flow(),
        caption="OptiStock probabilistic forecasting, SBC regime routing, and DDLT convolution architecture.",
        label="fig:pipe",
        full_width=True,
    )

    if fpit_sum is not None and not fpit_sum.empty:
        report.addSection("Daily Horizon PIT & CRPS Leaderboard")
        fpit_tbl = summarize_pit_leaderboard(fpit_sum)
        report.addTable(
            fpit_tbl,
            caption=r"Pooled daily forecast calibration & CRPS across all horizons (ideal uniform PIT has mean $0.500$ and SD $1/\sqrt{12} \approx 0.289$).",
            label="tbl:fpit",
            lines="booktabs",
            formats=_PIT_TABLE_FORMATS,
            bold_rows=[0],
        )

    if ddlt_sum is not None and not ddlt_sum.empty:
        report.addSection("Convolved Lead-Time Demand (DDLT) Calibration Leaderboard")
        ddlt_tbl = summarize_pit_leaderboard(ddlt_sum)
        report.addTable(
            ddlt_tbl,
            caption="Pooled Demand-During-Lead-Time (DDLT) calibration & CRPS after stochastic lead-time convolution.",
            label="tbl:ddlt-pit",
            lines="booktabs",
            formats=_PIT_TABLE_FORMATS,
            bold_rows=[0],
        )

    if wspl is not None and not wspl.empty:
        sub_wspl = wspl[(wspl["target"] == "all_horizons") & (wspl["quantile"] == "wspl")].copy()
        if not sub_wspl.empty:
            report.addSection("Weighted Scaled Pinball Loss (WSPL) by SBC Demand Regime")
            piv = sub_wspl.pivot_table(index="model", columns="group", values="wspl", aggfunc="mean").reset_index()
            piv["Model"] = piv["model"].map(fmt_model)
            rename_cols = {
                c: c.split("=", 1)[1].title() if "=" in c else c.title()
                for c in piv.columns
                if c not in ("model", "Model")
            }
            piv = piv.rename(columns=rename_cols)
            ordered = ["Model", *[c for c in ("Overall", "Smooth", "Erratic", "Intermittent", "Lumpy") if c in piv.columns]]
            piv = piv[ordered].sort_values(ordered[1])
            report.addTable(
                piv,
                caption="M5 Weighted Scaled Pinball Loss (WSPL) stratified by Syntetos-Boylan-Croston demand regime (lower = better).",
                label="tbl:wspl",
                lines="booktabs",
                formats={c: "{:.4f}" for c in ordered[1:]},
            )

    if timings is not None and not timings.empty:
        report.addSection("Computational Runtime per Fold")
        t_df = timings.copy()
        t_df["Model"] = t_df["model"].map(fmt_model)
        t_cols = ["Model", *[c for c in ("fit_sec", "eval_and_ddlt_sec", "total_sec") if c in t_df.columns]]
        t_df = t_df[t_cols].sort_values(t_cols[-1]).rename(
            columns={"fit_sec": "Fit Time (s)", "eval_and_ddlt_sec": "Predict + DDLT (s)", "total_sec": "Total (s)"}
        )
        report.addTable(
            t_df,
            caption="Mean wall-clock runtime per temporal cross-validation section (seconds).",
            label="tbl:timings",
            lines="booktabs",
            formats={c: "{:.2f}s" for c in t_df.columns if c != "Model"},
        )

    if wmape is not None and not wmape.empty:
        report.addTab(make_wmape_explorer(wmape), name="Quantile Accuracy")
    if ddlt_cov is not None and not ddlt_cov.empty:
        report.addTab(make_calibration_explorer(ddlt_cov, prefix="DDLT"), name="DDLT Calibration")
    if ddlt_hist is not None and not ddlt_hist.empty:
        report.addTab(make_pit_histogram_explorer(ddlt_hist, prefix="DDLT"), name="DDLT PIT Histograms")
    if fpit_cov is not None and not fpit_cov.empty:
        report.addTab(make_calibration_explorer(fpit_cov, prefix="Daily Forecast"), name="Daily Calibration")
    if fpit_hist is not None and not fpit_hist.empty:
        report.addTab(make_pit_histogram_explorer(fpit_hist, prefix="Daily Forecast"), name="Daily PIT Histograms")

    r_dest.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(r_dest))
    if export_pdf:
        report.export(str(r_dest.with_suffix(".pdf")))

    if s_dest is not None:
        deck = Presentation(
            f"OptiStock Forecast & Calibration ({out.name})",
            subtitle=r"Probabilistic Count Forecasting & Discrete Lead-Time Calibration ($D_t^{L+R}$)",
            theme="ocean",
            footer="OptiStock · Automated SvgFlow Deck",
            numbering="flat",
            references=REFERENCES,
        )
        deck.addTitleSlide(meta=f"Experiment Directory: {out.name}")
        deck.addTocSlide("Outline")
        deck.addSection("Scoring Rules & Leaderboards")
        s_eq = deck.addSlide(
            "Discrete PIT & Compound Lead-Time Convolution",
            subtitle=r"Strictly proper evaluation for zero-inflated & overdispersed counts",
            rows=1,
            cols=2,
            width_ratios=[0.95, 1.35],
        )
        s_eq.addBullets(
            [
                r"SBC routing {cite:syntetos2005} splits SKUs at $\text{ADI} = 1.32$ and $\text{CV}^2 = 0.49$",
                r"Non-randomized discrete PIT $\bar{F}_{\text{PIT}}(u)$ avoids artificial jitter on zero mass {cite:czado2009}",
                r"Uniform $\mathcal{U}(0,1)$ calibration implies $\mathbb{E}[\text{PIT}] = 0.5$ and $\text{SD} = 1/\sqrt{12} \approx 0.289$",
            ],
            row=0,
            col=0,
            title="Calibration Diagnostics",
            card=True,
        )
        s_eq.addEquation(
            [EQ_DISCRETE_PIT_CRPS, EQ_DDLT_CONVOLUTION],
            row=0,
            col=1,
            title="Scoring & DDLT Algebra",
            card=True,
        )

        lead_src = ddlt_sum if (ddlt_sum is not None and not ddlt_sum.empty) else fpit_sum
        if lead_src is not None and not lead_src.empty:
            s1 = deck.addSlide(
                "Probabilistic Calibration Leaderboard",
                subtitle="Models ranked by Continuous Ranked Probability Score (CRPS)",
                rows=1,
                cols=1,
            )
            s1.addTable(
                summarize_pit_leaderboard(lead_src).head(8),
                row=0,
                col=0,
                lines="booktabs",
                formats=_PIT_TABLE_FORMATS,
                bold_rows=[0],
                caption="Top models ranked by Continuous Ranked Probability Score (CRPS) {cite:gneiting2007}.",
                card=True,
            )
        deck.save(str(s_dest))
        if export_pdf:
            deck.export(str(s_dest.with_suffix(".pdf")), backend="playwright")

    return r_dest, s_dest

def build_inventory_policy_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
    export_pdf: bool = False,
) -> tuple[Path, Path | None]:
    """Generate HtmlReport and optional Presentation deck for `run_kings_vs_ddlt_experiment.py`."""
    out = Path(output_dir)
    r_dest = Path(report_path) if report_path else out / "inventory_policy_report.html"
    s_dest = Path(slides_path) if slides_path else (out / "inventory_policy_slides.html" if generate_slides else None)

    kd = pd.read_csv(out / "kings_vs_ddlt_summary.csv")
    iso = _read_optional(out / "kings_vs_ddlt_iso_service.csv")
    by_cat = _read_optional(out / "kings_vs_ddlt_by_cat.csv")

    report = HtmlReport(
        f"OptiStock Inventory Policy Frontier Report ({out.name})",
        description="King's Formula vs. Hybrid Forecast+King's vs. Exact DDLT Convolution across service quantiles.",
        footer="Generated automatically by OptiStock + SvgFlow",
        theme="ocean",
        max_width="wide",
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    report.addTab(None, name="Executive Summary")
    report.addSection("Steady-State Service-vs-Inventory Benchmark", label="sec:inv-ov")
    lead_tbl = summarize_kings_vs_ddlt_leaderboard(kd, iso, target_q=0.95)
    hm = build_iso_service_heatmap(iso) if iso is not None else None

    kpis: list[tuple[str, str, str, str]] = [
        (str(kd["policy"].nunique()), "Replenishment Policies", r"Evaluated over $\alpha \in [0.80, 0.99]$", "accent"),
        (f"{float(lead_tbl.iloc[0]['Fill Rate']):.2%}", r"Top Fill Rate ($\alpha = 0.95$)", str(lead_tbl.iloc[0]["Policy"]), "positive"),
    ]
    if "Iso-Service Stock Saving" in lead_tbl.columns and lead_tbl["Iso-Service Stock Saving"].notna().any():
        best_iso = float(lead_tbl["Iso-Service Stock Saving"].max())
        best_iso_pol = str(lead_tbl.loc[lead_tbl["Iso-Service Stock Saving"].idxmax(), "Policy"])
        kpis.append((f"{best_iso:+.1f}%", "Peak Iso-Service Saving", best_iso_pol, "positive"))
    report.addKpis(kpis)

    report.addText([
        "Classical Gaussian safety-stock control (King's Formula {cite:king2011, silver2017}) approximates "
        r"lead-time demand via its first two moments ($\mu_{\text{DDLT}}, \sigma_{\text{King}}$), whereas "
        r"OptiStock computes the exact discrete quantile $S_{\text{DDLT}}(\alpha) = F_{D_t^{L+R}}^{-1}(\alpha)$ "
        "from the compound convolution in {ref:eq:inv-formulation}.",
        r"{ref:tbl:inv-q95} summarizes steady-state service and average on-hand stock at nominal $\alpha = 0.95$. "
        "Explore interactive multi-policy Pareto efficiency frontiers in {ref:fig:pareto}"
        + (" and the lead-time x policy iso-service stock savings heatmap in {ref:fig:iso-hm}." if hm is not None else "."),
    ])
    report.addEquation(
        [EQ_KINGS_FORMULA, EQ_DDLT_CONVOLUTION],
        caption=r"Gaussian King's Formula base-stock level $S_{\text{King}}(\alpha)$ vs. exact compound discrete DDLT PMF $\mathbb{P}(D_{i,t}^{L+R} = k)$.",
        label="eq:inv-formulation",
    )

    fmt_map = {
        "Fill Rate": "{:.2%}",
        "Cycle SL": "{:.2%}",
        "Avg. On-Hand": "{:.2f}",
        "Total Lost Sales": "{:,d}",
        "Iso-Service Stock Saving": "{:+.2f}%",
    }
    report.addTable(
        lead_tbl,
        caption=r"Pooled steady-state replenishment policy leaderboard at nominal target quantile $\alpha = 0.95$.",
        label="tbl:inv-q95",
        lines="booktabs",
        formats={k: v for k, v in fmt_map.items() if k in lead_tbl.columns},
        bold_rows=[0],
    )

    if hm is not None:
        report.addSection("Iso-Service Inventory Reduction Heatmap")
        report.addFigure(
            hm,
            caption=r"Percentage reduction in average on-hand inventory achieved on the Pareto frontier while matching King's Formula (Ceiling) fill rate at $\alpha = 0.95$.",
            label="fig:iso-hm",
            full_width=True,
        )

    report.addTab(
        make_pareto_frontier_explorer(kd),
        name="Service Frontiers",
        caption="Multi-policy Fill Rate and Cycle Service Level vs. On-Hand Inventory efficiency frontiers.",
        label="fig:pareto",
    )

    if iso is not None and not iso.empty:
        report.addTab(
            make_iso_service_explorer(iso),
            name="Iso-Service Savings",
            caption="Interactive Pareto on-hand stock saving (%) across lead-time profiles and target quantile slider.",
            label="fig:iso-bars",
        )

    if by_cat is not None and not by_cat.empty:
        cat_df = by_cat.copy()
        if "lead_time_profile" not in cat_df.columns:
            cat_df["lead_time_profile"] = "overall"
        cat_df["lead_time_label"] = cat_df["lead_time_profile"].map(fmt_lead_time)
        cat_df["category"] = cat_df["cat_id"].astype(str)
        cat_expanded = expand_policy_views(cat_df)

        def _render_cat(key: dict, rows: dict) -> object:
            t = f"Category Frontier · {key['lead_time_label']} · {key['category']} ({key['policy_view']})"
            return build_pareto_frontier_figure(pd.DataFrame(rows), title=t)

        report.addTab(
            DataFramePlots(
                cat_expanded,
                keys=["lead_time_label", "category", "policy_view"],
                x="avg_on_hand",
                y="fill_rate",
                dropdowns=3,
                sort_keys=False,
                render=_render_cat,
            ),
            name="Category Frontiers",
        )

    r_dest.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(r_dest))
    if export_pdf:
        report.export(str(r_dest.with_suffix(".pdf")))

    if s_dest is not None:
        deck = Presentation(
            f"Inventory Policy Benchmark ({out.name})",
            subtitle=r"King's Formula ($S_{\text{King}}$) vs. Exact Discrete Convolution ($F_{D_t^{L+R}}^{-1}$)",
            theme="ocean",
            footer="OptiStock · Automated SvgFlow Deck",
            numbering="flat",
            references=REFERENCES,
        )
        deck.addTitleSlide(meta=f"Simulation Output: {out.name}")
        deck.addTocSlide("Outline")
        deck.addSection("Formulation & Frontier")
        s_math = deck.addSlide(
            r"Gaussian Safety Stock vs. Exact Compound Convolution",
            subtitle=r"Propagating zero-inflation & stochastic lead-time variance without normality assumptions",
            rows=1,
            cols=2,
            width_ratios=[0.95, 1.35],
        )
        s_math.addBullets(
            [
                r"King's Formula {cite:king2011} adds symmetric Gaussian buffer $\Phi^{-1}(\alpha)\sigma_{\text{King}}$",
                r"Over-stocks intermittent SKUs while under-covering bimodal lead-time spikes",
                r"Exact DDLT sets $S_{i,t}(\alpha) = F_{D_{i,t}^{L+R}}^{-1}(\alpha)$ via FFT/Numba convolution",
            ],
            row=0,
            col=0,
            title="Replenishment Policies",
            card=True,
        )
        s_math.addEquation(
            [EQ_KINGS_FORMULA, EQ_DDLT_CONVOLUTION],
            row=0,
            col=1,
            title="Base-Stock Equations",
            card=True,
        )

        s1 = deck.addSlide(
            r"Steady-State Policy Leaderboard ($\alpha = 0.95$)",
            subtitle="Exact DDLT convolution dominates Gaussian safety stock on the Pareto frontier",
            rows=1,
            cols=2,
            width_ratios=[1.45, 0.95],
        )
        s1.addTable(
            lead_tbl.head(8),
            row=0,
            col=0,
            lines="booktabs",
            formats={k: v for k, v in fmt_map.items() if k in lead_tbl.columns},
            caption="Top replenishment policies at q = 0.95 {cite:king2011}.",
            label="tbl:s-inv",
            card=True,
        )
        best_saving_txt = r"Exact $F_{D_t^{L+R}}^{-1}(\alpha)$ Convolution outperforms Gaussian safety stock ({ref:tbl:s-inv})."
        if "Iso-Service Stock Saving" in lead_tbl.columns and lead_tbl["Iso-Service Stock Saving"].notna().any():
            best_val = float(lead_tbl["Iso-Service Stock Saving"].max())
            best_pol = str(lead_tbl.loc[lead_tbl["Iso-Service Stock Saving"].idxmax(), "Policy"])
            best_saving_txt = (
                f"{best_val:+.1f}% On-Hand Saved\n{best_pol} matches King's Ceiling fill rate at $\\alpha = 0.95$ "
                "with lower inventory ({ref:tbl:s-inv})."
            )
        s1.addTextBox(best_saving_txt, row=0, col=1, title="Iso-Service Efficiency", card=True, align="center", valign="center")
        if hm is not None:
            deck.addSlide("Iso-Service Inventory Reduction Heatmap", canvas=hm)
        deck.save(str(s_dest))
        if export_pdf:
            deck.export(str(s_dest.with_suffix(".pdf")), backend="playwright")

    return r_dest, s_dest

def build_newsvendor_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
    export_pdf: bool = False,
) -> tuple[Path, Path | None]:
    """Generate HtmlReport and optional Presentation deck for `run_newsvendor_cost_simulation.py`."""
    out = Path(output_dir)
    r_dest = Path(report_path) if report_path else out / "newsvendor_report.html"
    s_dest = Path(slides_path) if slides_path else (out / "newsvendor_slides.html" if generate_slides else None)

    nv = pd.read_csv(out / "newsvendor_cost_summary.csv")
    nv_reg = _read_optional(out / "newsvendor_cost_by_regime.csv")
    fcst_diag = _read_optional(out / "forecast_point_diagnostics.csv")

    report = HtmlReport(
        f"OptiStock Multi-Product Newsvendor Report ({out.name})",
        description="Working-capital-constrained multi-product newsvendor optimization across lead-time & economic regimes.",
        footer="Generated automatically by OptiStock + SvgFlow",
        theme="ocean",
        max_width="wide",
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    nv_lead, n_cells = summarize_newsvendor_leaderboard(nv)
    hm = build_newsvendor_savings_heatmap(nv)
    nv_raincloud = build_newsvendor_savings_raincloud(nv)
    nv_ecdf = build_newsvendor_savings_ecdf(nv)
    winner_name = str(nv_lead.iloc[0]["Policy"])
    winner_sav = float(nv_lead.iloc[0]["Vs. King's Ceil"])
    winner_cost = float(nv_lead.iloc[0]["Pooled Op. Cost"])
    wins_col = f"Cells Won (/{n_cells})"
    winner_wins = int(nv_lead.iloc[0][wins_col])

    report.addTab(None, name="Executive Summary")
    report.addSection(f"Constrained Multi-Product Newsvendor Benchmark ({n_cells} Regime Cells)", label="sec:nv-ov")
    report.addKpis([
        (f"{winner_sav:+.2f}%", "Mean Cost Reduction", f"{winner_name} vs. King's Ceil", "positive"),
        (f"${winner_cost / 1e6:.2f}M", "Lowest Pooled Op. Cost", f"Across all {n_cells} regime cells", "positive"),
        (f"{winner_wins} / {n_cells}", "Regime Cells Won", r"Dual shadow price $\lambda_t^* \ge 0$", "accent"),
    ])
    report.addText([
        r"Under a daily store working-capital cap $B_t$, OptiStock solves the KKT Lagrangian optimality system "
        "in {ref:eq:nv-kkt} via vectorized bisection on the shadow price $\\lambda_t^* \\ge 0$, shrinking each SKU's "
        "critical fractile proportionally to unit purchase cost $c_i$ {cite:silver2017}.",
        f"Across all {n_cells} operational regime cells, {winner_name} achieves the lowest pooled operational cost "
        f"({winner_cost:,.0f} USD in {{ref:tbl:nv-lead}}), averaging {winner_sav:+.2f}% cost reduction vs. King's "
        f"Newsvendor Ceiling {{cite:king2011}} and winning {winner_wins} of {n_cells} cells. Inspect cell-level "
        + ("savings in {ref:fig:nv-hm}, " if hm is not None else "")
        + "budget curves in {ref:fig:nv-budget}, and stacked cost decompositions in {ref:fig:nv-stack}.",
    ])
    report.addEquation(
        EQ_CONSTRAINED_NEWSVENDOR,
        caption=r"Lagrangian dual shadow-price critical fractile $S_{i,t}^*(\lambda_t^*)$ under unit margin $p_i - c_i$, goodwill penalty $g_i$, holding cost $h_i$, and budget $B_t$.",
        label="eq:nv-kkt",
    )

    nv_formats = {
        "Pooled Op. Cost": "${:,.0f}",
        "Holding Cost": "${:,.0f}",
        "Underage Cost": "${:,.0f}",
        "Vs. King's Ceil": "{:+.2f}%",
        "Mean Fill Rate": "{:.2%}",
        "Avg. On-Hand": "{:.2f}",
        wins_col: "{:d}",
    }
    report.addTable(
        nv_lead,
        caption=f"Pooled multi-product newsvendor operational cost leaderboard across {n_cells} regime cells.",
        label="tbl:nv-lead",
        lines="booktabs",
        formats=nv_formats,
        bold_rows=[0],
    )

    if hm is not None:
        report.addSection("Cost Reduction Heatmap Across Lead-Time & Economic Scenarios")
        report.addFigure(
            hm,
            caption="Mean operational cost reduction (%) of the best DDLT policy relative to King's Newsvendor (Ceiling) across working-capital budgets.",
            label="fig:nv-hm",
            full_width=True,
        )

    if nv_raincloud is not None or nv_ecdf is not None:
        report.addSection("Cell-Level Savings Distribution & Stochastic Dominance")
        if nv_raincloud is not None:
            report.addFigure(
                nv_raincloud,
                caption=f"Half-violin raincloud distribution of per-cell operational cost savings (%) vs. King's Ceil across all {n_cells} regime cells.",
                label="fig:nv-raincloud",
                full_width=True,
            )
        if nv_ecdf is not None:
            report.addFigure(
                nv_ecdf,
                caption=r"Complementary ECDF $\mathbb{P}(\text{Saving} > x)$ showing the share of regime cells where each policy outperforms King's Ceil by more than $x\%$.",
                label="fig:nv-ecdf",
                full_width=True,
            )

    if fcst_diag is not None and not fcst_diag.empty:
        report.addSection("Underlying Point-Forecast Accuracy Diagnostics")
        diag = (
            fcst_diag.groupby("model", as_index=False)
            .agg(
                bias_pct=("bias_pct", "mean"),
                daily_wmape=("daily_mean_wmape_pct", "mean"),
                h14_wmape=("horizon14_sum_wmape_pct", "mean"),
            )
            .sort_values("h14_wmape")
        )
        diag["Model"] = diag["model"].map(fmt_model)
        diag = diag[["Model", "bias_pct", "daily_wmape", "h14_wmape"]].rename(
            columns={
                "bias_pct": "Mean Bias (%)",
                "daily_wmape": "Daily Mean WMAPE (%)",
                "h14_wmape": "14-Day Sum WMAPE (%)",
            }
        )
        report.addTable(
            diag,
            caption="Point-forecast bias and WMAPE across temporal cross-validation sections.",
            label="tbl:nv-fcst",
            lines="booktabs",
            formats={
                "Mean Bias (%)": "{:+.2f}%",
                "Daily Mean WMAPE (%)": "{:.2f}%",
                "14-Day Sum WMAPE (%)": "{:.2f}%",
            },
        )

    report.addTab(
        make_newsvendor_budget_explorer(nv),
        name="Cost vs. Budget",
        caption="Operational cost ($K) and percentage savings across working-capital budget regimes.",
        label="fig:nv-budget",
    )
    report.addTab(
        make_newsvendor_stacked_cost_explorer(nv),
        name="Stacked Cost Breakdown",
        caption="True stacked operational cost breakdown (Holding + Lost Margin + Goodwill Shortage Penalty).",
        label="fig:nv-stack",
    )
    if nv_reg is not None and not nv_reg.empty:
        report.addTab(
            make_newsvendor_sbc_regime_explorer(nv_reg),
            name="SBC Demand Regimes",
            caption="Operational cost breakdown stratified by Syntetos-Boylan-Croston demand regime {cite:syntetos2005}.",
            label="fig:nv-sbc",
        )

    r_dest.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(r_dest))
    if export_pdf:
        report.export(str(r_dest.with_suffix(".pdf")))

    if s_dest is not None:
        deck = Presentation(
            f"Multi-Product Newsvendor Economics ({out.name})",
            subtitle=r"Dual Shadow-Price Replenishment ($\lambda_t^* \ge 0$) Across Lead-Time & Economic Regimes",
            theme="ocean",
            footer="OptiStock · Automated SvgFlow Deck",
            numbering="flat",
            references=REFERENCES,
        )
        deck.addTitleSlide(meta=f"Benchmark Output: {out.name} · {n_cells} Regime Cells")
        deck.addTocSlide("Outline")
        deck.addSection("Lagrangian Policy & Pooled Economics")
        s_kkt = deck.addSlide(
            r"Budget-Constrained Multi-Product Newsvendor ($B_t$ Cap)",
            subtitle=r"Exact discrete KKT critical fractile solved via Numba shadow-price bisection",
            rows=2,
            cols=1,
            height_ratios=[0.95, 1.05],
        )
        s_kkt.addEquation(EQ_CONSTRAINED_NEWSVENDOR, row=0, col=0, title="Lagrangian Optimality Condition", card=True)
        s_kkt.addBullets(
            [
                r"Unconstrained ($\lambda_t^* = 0$): reduces to exact item-level critical fractile $u_i / (u_i + h_i)$ where $u_i = p_i - c_i + g_i$",
                r"Binding budget ($\lambda_t^* > 0$): penalizes expensive SKUs proportionally to unit cost $c_i$ {cite:silver2017}",
            ],
            row=1,
            col=0,
            title="Economic Interpretation",
            card=True,
        )

        s1 = deck.addSlide(
            "Pooled Multi-Product Newsvendor Leaderboard",
            subtitle=f"{winner_name} leads across {n_cells} (lead-time x scenario x budget) cells",
            rows=1,
            cols=2,
            width_ratios=[1.55, 0.9],
        )
        s1.addTable(
            nv_lead[["Policy", "Pooled Op. Cost", "Vs. King's Ceil", "Mean Fill Rate", wins_col]],
            row=0,
            col=0,
            lines="booktabs",
            formats={k: nv_formats[k] for k in ("Pooled Op. Cost", "Vs. King's Ceil", "Mean Fill Rate", wins_col)},
            caption=f"Pooled operational cost across {n_cells} cells {{cite:silver2017}}.",
            label="tbl:s-nv",
            card=True,
        )
        s1.addTextBox(
            f"{winner_sav:+.2f}%\nMean operational cost reduction by {winner_name}\n"
            f"($\\lambda_t^* \\ge 0$ solver, {winner_wins}/{n_cells} cells won, {{ref:tbl:s-nv}}).",
            row=0,
            col=1,
            title="Best Policy Impact",
            card=True,
            align="center",
            valign="center",
        )
        if hm is not None:
            deck.addSlide("DDLT Cost Savings Across Lead-Time & Economic Regimes", canvas=hm)
        if nv_raincloud is not None:
            deck.addSlide("Cell-Level Cost Savings Distribution (Raincloud)", canvas=nv_raincloud)
        deck.save(str(s_dest))
        if export_pdf:
            deck.export(str(s_dest.with_suffix(".pdf")), backend="playwright")

    return r_dest, s_dest

def build_pipeline_report(
    output_dir: Path | str,
    *,
    suffix: str = "",
    report_path: Path | str | None = None,
    export_pdf: bool = False,
) -> Path:
    """Generate a compact single-file HtmlReport for `run_m5_pipeline.py` outputs."""
    out = Path(output_dir)
    r_dest = Path(report_path) if report_path else out / f"pipeline_report{suffix}.html"

    wmape = _read_optional(out / f"wmape_store{suffix}.csv")
    wmape_cat = _read_optional(out / f"wmape_store_cat{suffix}.csv")
    sim = _read_optional(out / f"simulation_store{suffix}.csv")
    bench = _read_optional(out / f"decision_benchmark{suffix}.csv")
    cal_cov = _read_optional(out / f"ddlt_calibration_coverage{suffix}.csv")
    cal_pit = _read_optional(out / f"ddlt_calibration_pit{suffix}.csv")

    report = HtmlReport(
        f"OptiStock End-to-End Store Pipeline Report ({out.name})",
        description="Store-level demand forecast WMAPE, DDLT calibration, and inventory simulation KPIs.",
        footer="Generated automatically by OptiStock + SvgFlow",
        theme="ocean",
        max_width="wide",
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )
    report.addTab(None, name="Overview")
    report.addSection("Pipeline Architecture & Store KPIs")
    report.addText(
        r"End-to-end store execution summary propagating daily forecasts through compound lead-time convolution "
        r"$D_{i,t}^{L+R}$ and constrained replenishment optimization."
    )
    report.addFigure(
        build_optistock_pipeline_flow(),
        caption="OptiStock store replenishment pipeline.",
        label="fig:p-flow",
        full_width=True,
    )

    if bench is not None and not bench.empty:
        report.addSection("Decision Benchmark vs. Empirical Baseline")
        b_df = bench.copy()
        if "model" in b_df.columns:
            b_df["model"] = b_df["model"].map(fmt_model)
        report.addTable(
            b_df,
            caption="Simulated inventory and profitability comparison across models.",
            label="tbl:p-bench",
            lines="booktabs",
            formats={
                "fill_rate": "{:.2%}",
                "cycle_service_level": "{:.2%}",
                "avg_on_hand": "{:.2f}",
                "inventory_turnover": "{:.2f}",
                "total_lost_sales": "{:,d}",
                "total_profit": "${:,.0f}",
                "profit_margin_pct": "{:.2f}%",
            },
        )
    elif sim is not None and not sim.empty:
        report.addSection("Store Inventory Simulation Summary")
        report.addTable(sim, caption="Store-level simulated inventory performance.", lines="booktabs")

    if wmape is not None and not wmape.empty:
        report.addSection("Store Forecast Accuracy (WMAPE)")
        report.addTable(
            wmape,
            caption="Store-level horizon WMAPE breakdown.",
            lines="booktabs",
            formats={"wmape": "{:.2f}%", "under_wmape": "{:.2f}%", "over_wmape": "{:.2f}%"},
        )
    if wmape_cat is not None and not wmape_cat.empty:
        report.addSection("Category Forecast Accuracy")
        report.addTable(
            wmape_cat,
            caption="Store x Category forecast WMAPE breakdown.",
            lines="booktabs",
            formats={"wmape": "{:.2f}%", "under_wmape": "{:.2f}%", "over_wmape": "{:.2f}%"},
        )

    if cal_cov is not None and not cal_cov.empty:
        cov = cal_cov.rename(columns={"store_id": "target"}) if "store_id" in cal_cov.columns else cal_cov
        if "gap_pp" not in cov.columns and {"pit_coverage", "level"}.issubset(cov.columns):
            cov = cov.assign(gap_pp=(cov["pit_coverage"] - cov["level"]) * 100.0)
        report.addTab(make_calibration_explorer(cov, prefix="Store DDLT"), name="DDLT Calibration")
    if cal_pit is not None and not cal_pit.empty:
        pit = cal_pit.rename(columns={"store_id": "target"}) if "store_id" in cal_pit.columns else cal_pit
        report.addTab(make_pit_histogram_explorer(pit, prefix="Store DDLT"), name="PIT Histograms")

    r_dest.parent.mkdir(parents=True, exist_ok=True)
    report.save(str(r_dest))
    if export_pdf:
        report.export(str(r_dest.with_suffix(".pdf")))
    return r_dest

def generate_experiment_artifacts(
    target_dir: Path | str,
    *,
    generate_slides: bool = True,
) -> list[Path]:
    """Auto-detect experiment CSVs in `target_dir` and generate HTML reports & slide decks."""
    target = Path(target_dir)
    written: list[Path] = []

    if (target / "newsvendor_cost_summary.csv").exists():
        r, s = build_newsvendor_report(target, generate_slides=generate_slides)
        written.extend([p for p in (r, s) if p is not None])

    if (target / "kings_vs_ddlt_summary.csv").exists():
        r, s = build_inventory_policy_report(target, generate_slides=generate_slides)
        written.extend([p for p in (r, s) if p is not None])

    if (target / "forecast_pit_summary.csv").exists() or (target / "quantile_wmape_summary.csv").exists():
        r, s = build_forecast_report(target, generate_slides=generate_slides)
        written.extend([p for p in (r, s) if p is not None])

    for wm_file in sorted(target.glob("wmape_store*.csv")):
        if wm_file.name.startswith("wmape_store_cat"):
            continue
        suffix = wm_file.stem.removeprefix("wmape_store")
        written.append(build_pipeline_report(target, suffix=suffix))

    if not written and any(p.is_dir() for p in target.iterdir()):
        r, s = build_m5_suite_report(target, generate_slides=generate_slides)
        written.extend([p for p in (r, s) if p is not None])

    return written
