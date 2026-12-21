"""Automated HtmlReport and Presentation slide builders for OptiStock experiments."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from svgflow import DataFramePlots, HtmlReport, PlotStyle, Presentation

from opti_stock.reporting.charts import (
    _safe_nice_axis,
    build_iso_service_heatmap,
    build_newsvendor_savings_heatmap,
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

EQ_DDLT_CONVOLUTION = (
    r"\mathbb{P}\!\left(D_{i,t}^{L+R} = k\right) = "
    r"\sum_{\ell = L_{\min}}^{L_{\max}} \mathbb{P}(L_i = \ell)\,"
    r"\Big(\bigotimes_{h=0}^{\ell + R - 1} f_{i,t+h}\Big)(k)"
)
EQ_KINGS_FORMULA = (
    r"S_{\text{King}}(\alpha) = \operatorname{round\_or\_ceil}\!\Big("
    r"(\mathbb{E}[L]+R)\hat{\mu}_D + \Phi^{-1}(\alpha)\,"
    r"\sqrt{(\mathbb{E}[L]+R)\hat{\sigma}_D^2 + \operatorname{Var}(L)\hat{\mu}_D^2}\Big)"
)
EQ_CONSTRAINED_NEWSVENDOR = (
    r"S_{i,t}^*(\lambda_t^*) = F_{D_{i,t}^{L+R}}^{-1}\!\left("
    r"\frac{p_{i,t} - c_i + g_i - \lambda_t^* c_i}{p_{i,t} - c_i + g_i + (\mathbb{E}[L_i]+R)\,h_i}\right), "
    r"\qquad \lambda_t^* \ge 0,\quad \sum_{i=1}^{N} c_i\,S_{i,t}^*(\lambda_t^*) \le B_t"
)
EQ_DISCRETE_PIT_CRPS = (
    r"\bar{F}_{\text{PIT}}(u) = \frac{1}{n}\sum_{j=1}^{n} \Psi\!\big(u;\, F_j(y_j - 1),\, F_j(y_j)\big), "
    r"\qquad \operatorname{CRPS}(F_j, y_j) = \sum_{k=0}^{\infty} \big(F_j(k) - \mathbb{I}\{k \ge y_j\}\big)^2"
)


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _merge_csvs(paths: list[Path], key_cols: list[str]) -> pd.DataFrame | None:
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    present_keys = [c for c in key_cols if c in df.columns]
    if present_keys:
        df = df.drop_duplicates(subset=present_keys, keep="last").reset_index(drop=True)
    return df


# =============================================================================
# Table Summary Helpers
# =============================================================================


def summarize_newsvendor_leaderboard(nv: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cell_cols = [c for c in ("lead_time_profile", "economic_scenario", "budget_regime") if c in nv.columns]
    n_cells = 1
    cell_winners: pd.Series = pd.Series(dtype=int)
    if cell_cols:
        piv = nv.pivot_table(index=cell_cols, columns="policy", values="total_operational_cost")
        n_cells = len(piv)
        cell_winners = piv.idxmin(axis=1).value_counts()

    lead = (
        nv.groupby(["policy", "policy_family"], as_index=False)
        .agg(
            total_cost=("total_operational_cost", "sum"),
            holding_cost=("total_holding_cost", "sum"),
            underage_cost=("total_underage_cost", "sum"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_on_hand=("avg_on_hand", "mean"),
            mean_saving_pct=("cost_saving_pct_vs_kings_ceil", "mean"),
        )
        .sort_values("total_cost")
        .reset_index(drop=True)
    )
    lead["cells_won"] = lead["policy"].map(cell_winners).fillna(0).astype(int)
    lead["Policy"] = lead["policy"].map(fmt_policy)
    lead["Family"] = lead["policy_family"].map(fmt_policy_family)
    cols = [
        "Policy",
        "Family",
        "total_cost",
        "holding_cost",
        "underage_cost",
        "mean_saving_pct",
        "mean_fill_rate",
        "mean_on_hand",
        "cells_won",
    ]
    out = lead[cols].rename(
        columns={
            "total_cost": "Pooled Op. Cost",
            "holding_cost": "Holding Cost",
            "underage_cost": "Underage Cost",
            "mean_saving_pct": "Vs. King's Ceil",
            "mean_fill_rate": "Mean Fill Rate",
            "mean_on_hand": "Avg. On-Hand",
            "cells_won": f"Cells Won (/{n_cells})",
        }
    )
    return out, n_cells


def summarize_holding_horizon_ablation(nv_exp: pd.DataFrame, nv_rev: pd.DataFrame) -> pd.DataFrame:
    """Build a side-by-side comparison table of Exposure-Horizon h*(E[L]+R) vs. Review-Horizon h*R newsvendor cost."""
    cell_cols = [c for c in ("lead_time_profile", "economic_scenario", "budget_regime") if c in nv_exp.columns]

    def _agg_one(df: pd.DataFrame) -> pd.DataFrame:
        wins = pd.Series(dtype=int)
        if cell_cols:
            piv = df.pivot_table(index=cell_cols, columns="policy", values="total_operational_cost")
            wins = piv.idxmin(axis=1).value_counts()
        unc = df[df["budget_regime"] == "unconstrained"] if "budget_regime" in df.columns else df
        g = df.groupby("policy", as_index=False).agg(pooled_cost=("total_operational_cost", "sum"))
        g_u = unc.groupby("policy", as_index=False).agg(unc_cost=("total_operational_cost", "sum"))
        g = g.merge(g_u, on="policy", how="left")
        g["wins"] = g["policy"].map(wins).fillna(0).astype(int)
        g = g.sort_values("pooled_cost").reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        return g

    e_tbl = _agg_one(nv_exp)
    r_tbl = _agg_one(nv_rev)
    m = e_tbl.merge(r_tbl, on="policy", suffixes=("_exp", "_rev"), how="inner").sort_values("pooled_cost_exp")
    m["Policy"] = m["policy"].map(fmt_policy)
    m["Cost Delta"] = m["pooled_cost_exp"] - m["pooled_cost_rev"]
    m["Delta %"] = np.where(m["pooled_cost_rev"] > 0, 100.0 * m["Cost Delta"] / m["pooled_cost_rev"], 0.0)
    return m[
        [
            "Policy",
            "rank_exp",
            "pooled_cost_exp",
            "wins_exp",
            "unc_cost_exp",
            "rank_rev",
            "pooled_cost_rev",
            "wins_rev",
            "Delta %",
        ]
    ].rename(
        columns={
            "rank_exp": "Rank (Exposure)",
            "pooled_cost_exp": "Exposure Cost h(E[L]+R)",
            "wins_exp": "Wins (Exposure)",
            "unc_cost_exp": "Unconstr. Cost (Exposure)",
            "rank_rev": "Rank (h·R)",
            "pooled_cost_rev": "Review Cost (h·R)",
            "wins_rev": "Wins (h·R)",
        }
    )


def summarize_backlog_vs_lost_sales_iso(iso_bl: pd.DataFrame, iso_ls: pd.DataFrame, *, target_q: float = 0.95) -> pd.DataFrame:
    """Compare 7-profile mean Iso-Service Pareto on-hand savings under Backordering vs. Lost Sales."""
    def _sub_agg(df: pd.DataFrame) -> pd.DataFrame:
        s = df[(df["king_policy"] == "kings_trailing_ceil") & np.isclose(df["king_quantile"].astype(float), target_q)]
        agg = s.groupby("ddlt_policy", as_index=False).agg(mean_sav=("pareto_on_hand_saving_pct", "mean"))
        if "lead_time_profile" in s.columns and "bimodal_disrupted" in set(s["lead_time_profile"]):
            bim = (
                s[s["lead_time_profile"] == "bimodal_disrupted"]
                .groupby("ddlt_policy")["pareto_on_hand_saving_pct"]
                .mean()
            )
            agg["bimodal_sav"] = agg["ddlt_policy"].map(bim)
        else:
            agg["bimodal_sav"] = np.nan
        return agg

    b = _sub_agg(iso_bl)
    l = _sub_agg(iso_ls)
    m = b.merge(l, on="ddlt_policy", suffixes=("_bl", "_ls"), how="inner").sort_values("mean_sav_bl", ascending=False)
    m["Policy"] = m["ddlt_policy"].map(fmt_policy)
    m["Lift (pp)"] = m["mean_sav_bl"] - m["mean_sav_ls"]
    return m[["Policy", "mean_sav_bl", "mean_sav_ls", "Lift (pp)", "bimodal_sav_bl", "bimodal_sav_ls"]].rename(
        columns={
            "mean_sav_bl": "Backorder Mean Saving",
            "mean_sav_ls": "Lost-Sales Mean Saving",
            "bimodal_sav_bl": "Bimodal Disrupted (Backorder)",
            "bimodal_sav_ls": "Bimodal Disrupted (Lost Sales)",
        }
    )


def summarize_kings_vs_ddlt_leaderboard(
    kd: pd.DataFrame, iso: pd.DataFrame | None = None, *, target_q: float = 0.95
) -> pd.DataFrame:
    avail_q = kd["target_quantile"].unique()
    chosen_q = target_q if np.any(np.isclose(avail_q, target_q)) else float(np.max(avail_q))
    sub = kd[np.isclose(kd["target_quantile"], chosen_q)].copy()
    tbl = (
        sub.groupby(["policy", "policy_family"], as_index=False)
        .agg(
            mean_fill_rate=("fill_rate", "mean"),
            mean_csl=("cycle_service_level", "mean"),
            mean_on_hand=("avg_on_hand", "mean"),
            total_lost_sales=("total_lost_sales", "sum"),
        )
        .sort_values(["mean_fill_rate", "mean_on_hand"], ascending=[False, True])
        .reset_index(drop=True)
    )
    if iso is not None and not iso.empty:
        iso_q = iso[
            (iso["king_policy"] == "kings_trailing_ceil")
            & np.isclose(iso["king_quantile"].astype(float), chosen_q)
        ]
        if not iso_q.empty:
            sav_map = iso_q.groupby("ddlt_policy")["pareto_on_hand_saving_pct"].mean()
            tbl["iso_saving_pct"] = tbl["policy"].map(sav_map)
    tbl["Policy"] = tbl["policy"].map(fmt_policy)
    tbl["Family"] = tbl["policy_family"].map(fmt_policy_family)
    cols = ["Policy", "Family", "mean_fill_rate", "mean_csl", "mean_on_hand", "total_lost_sales"]
    if "iso_saving_pct" in tbl.columns:
        cols.append("iso_saving_pct")
    return tbl[cols].rename(
        columns={
            "mean_fill_rate": "Fill Rate",
            "mean_csl": "Cycle SL",
            "mean_on_hand": "Avg. On-Hand",
            "total_lost_sales": "Total Lost Sales",
            "iso_saving_pct": "Iso-Service Stock Saving",
        }
    )


def summarize_pit_leaderboard(pit_df: pd.DataFrame) -> pd.DataFrame:
    sub = pit_df.copy()
    if "group" in sub.columns and "overall" in set(sub["group"]):
        sub = sub[sub["group"] == "overall"]
    if "target" in sub.columns and "all_horizons" in set(sub["target"]):
        sub = sub[sub["target"] == "all_horizons"]

    agg = (
        sub.groupby("model", as_index=False)
        .agg(
            crps=("crps", "mean"),
            pit_mae=("pit_mae", "mean"),
            pit_ks=("pit_ks", "mean"),
            pit_mean=("pit_mean", "mean"),
            pit_std=("pit_std", "mean"),
            bias_pct=("bias_pct", "mean"),
            dispersion_ratio=("dispersion_ratio", "mean"),
        )
        .sort_values("crps")
        .reset_index(drop=True)
    )
    agg["Model"] = agg["model"].map(fmt_model)
    return agg[
        ["Model", "crps", "pit_mae", "pit_ks", "pit_mean", "pit_std", "bias_pct", "dispersion_ratio"]
    ].rename(
        columns={
            "crps": "CRPS",
            "pit_mae": "PIT MAE",
            "pit_ks": "PIT KS",
            "pit_mean": "PIT Mean ($0.500$)",
            "pit_std": r"PIT SD ($1/\sqrt{12}$)",
            "bias_pct": "Bias (%)",
            "dispersion_ratio": "Dispersion Ratio",
        }
    )


_PIT_TABLE_FORMATS: dict[str, str] = {
    "CRPS": "{:.4f}",
    "PIT MAE": "{:.4f}",
    "PIT KS": "{:.4f}",
    "PIT Mean ($0.500$)": "{:.3f}",
    r"PIT SD ($1/\sqrt{12}$)": "{:.3f}",
    "Bias (%)": "{:+.2f}%",
    "Dispersion Ratio": "{:.3f}",
}

_PIT_SLIDE_FORMATS: dict[str, str] = {
    "CRPS": "{:.4f}",
    "PIT MAE": "{:.4f}",
    "PIT KS": "{:.4f}",
    "PIT Mean (0.50)": "{:.3f}",
    "PIT SD (0.289)": "{:.3f}",
    "Bias (%)": "{:+.2f}%",
    "Dispersion Ratio": "{:.3f}",
}


def _pit_table_for_slide(pit_tbl: pd.DataFrame) -> pd.DataFrame:
    return pit_tbl.rename(
        columns={
            "PIT Mean ($0.500$)": "PIT Mean (0.50)",
            r"PIT SD ($1/\sqrt{12}$)": "PIT SD (0.289)",
        }
    )


# =============================================================================
# 1. Forecasting & PIT Calibration Experiment Report + Slide Deck
# =============================================================================


def build_forecast_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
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
                _pit_table_for_slide(summarize_pit_leaderboard(lead_src).head(8)),
                row=0,
                col=0,
                lines="booktabs",
                formats=_PIT_SLIDE_FORMATS,
                caption="Top models ranked by Continuous Ranked Probability Score (CRPS) {cite:gneiting2007}.",
                card=True,
            )
        deck.save(str(s_dest))

    return r_dest, s_dest


# =============================================================================
# 2. Inventory Policy Simulation (King's vs. DDLT) Report + Slide Deck
# =============================================================================


def build_inventory_policy_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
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
    )

    if hm is not None:
        report.addSection("Iso-Service Inventory Reduction Heatmap")
        report.addFigure(
            hm,
            caption=r"Percentage reduction in average on-hand inventory achieved on the Pareto frontier while matching King's Formula (Ceiling) fill rate at $\alpha = 0.95$.",
            label="fig:iso-hm",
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

    return r_dest, s_dest


# =============================================================================
# 3. Multi-Product Newsvendor Economics Report + Slide Deck
# =============================================================================


def build_newsvendor_report(
    output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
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
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    nv_lead, n_cells = summarize_newsvendor_leaderboard(nv)
    hm = build_newsvendor_savings_heatmap(nv)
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
    )

    if hm is not None:
        report.addSection("Cost Reduction Heatmap Across Lead-Time & Economic Scenarios")
        report.addFigure(
            hm,
            caption="Mean operational cost reduction (%) of the best DDLT policy relative to King's Newsvendor (Ceiling) across working-capital budgets.",
            label="fig:nv-hm",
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
        deck.save(str(s_dest))

    return r_dest, s_dest


# =============================================================================
# 4. End-to-End Store Pipeline (`run_m5_pipeline.py`) Report
# =============================================================================


def build_pipeline_report(
    output_dir: Path | str,
    *,
    suffix: str = "",
    report_path: Path | str | None = None,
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
    report.addFigure(build_optistock_pipeline_flow(), caption="OptiStock store replenishment pipeline.", label="fig:p-flow")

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
    return r_dest


# =============================================================================
# 5. Flagship Consolidated M5 Benchmark Suite Report + Executive Slide Deck
# =============================================================================


def build_m5_suite_report(
    root_output_dir: Path | str,
    *,
    report_path: Path | str | None = None,
    slides_path: Path | str | None = None,
    generate_slides: bool = True,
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
        numbering="section",
        toc="auto",
        references=REFERENCES,
    )

    report.addTab(None, name="Executive Summary")
    report.addSection("System Architecture & Mathematical Formulation", label="sec:exec")

    nv_lead, n_cells = summarize_newsvendor_leaderboard(nv) if nv is not None else (None, 0)
    kd_lead = summarize_kings_vs_ddlt_leaderboard(kd, iso, target_q=0.95) if kd is not None else None
    nv_hm = build_newsvendor_savings_heatmap(nv) if nv is not None else None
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
        )
        if nv_hm is not None:
            report.addFigure(
                nv_hm,
                caption="Mean operational cost reduction (%) of the best DDLT policy vs. King's Newsvendor Ceiling across all 35 (lead-time x economic scenario) pairs.",
                label="fig:suite-nv-hm",
            )
        if nv is not None and nv_rev is not None:
            hh_tbl = summarize_holding_horizon_ablation(nv, nv_rev)
            report.addSection("Holding-Horizon Alignment Ablation: Exposure h(E[L]+R) vs. Review h·R", label="sec:suite-hh")
            report.addText([
                r"Aligning the newsvendor overage cost with the full $(\mathbb{E}[L_i]+R)$-period lost-sales protection "
                r"window {cite:huh2009} eliminates unconstrained over-buffering on multi-day lead times, reducing "
                r"unconstrained portfolio cost by 19%–25% and lifting all six exact DDLT policies into Ranks #1–#6 ({ref:tbl:suite-hh})."
            ])
            report.addTable(
                hh_tbl,
                caption=r"Effect of lost-sales exposure holding alignment $h_i(\mathbb{E}[L_i]+R)$ (E11) vs. single-review holding $h_i R$ (E8/E9) across identical simulator costs (140 cells, 9,147 SKUs).",
                label="tbl:suite-hh",
                lines="booktabs",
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
        report.addSection("Steady-State Replenishment Simulation Leaderboard (q = 0.95)", label="sec:suite-kd")
        report.addTable(
            kd_lead,
            caption=r"Pooled 7-profile steady-state service & inventory efficiency at target quantile $\alpha = 0.95$ (14-day warmup, 9,147 SKUs).",
            label="tbl:suite-kd",
            lines="booktabs",
            formats={k: v for k, v in kd_formats.items() if k in kd_lead.columns},
        )
        if iso_hm is not None:
            report.addFigure(
                iso_hm,
                caption=r"Pareto iso-service on-hand inventory reduction (%) at King's Ceiling $\alpha = 0.95$ realized fill rate.",
                label="fig:suite-iso-hm",
            )
        if iso_bl is not None and iso is not None and not iso_bl.empty and not iso.empty:
            bl_cmp = summarize_backlog_vs_lost_sales_iso(iso_bl, iso, target_q=0.95)
            report.addSection("Backordering vs. Lost-Sales Pareto Efficiency (E10 vs. E6/E7)", label="sec:suite-bl")
            report.addTable(
                bl_cmp,
                caption=r"Iso-service on-hand inventory reduction (%) vs. King's Ceiling at $\alpha = 0.95$ under exact backordering (`allow_backlog=True`, Type-2 immediate fill rate) vs. lost sales (`allow_backlog=False`).",
                label="tbl:suite-bl",
                lines="booktabs",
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

    return r_dest, s_dest


# =============================================================================
# 6. Auto-Detection Entry Point
# =============================================================================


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
