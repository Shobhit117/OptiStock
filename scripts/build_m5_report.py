"""Build an interactive svgflow HTML report from the M5 experiment CSV outputs.

Usage:  python scripts/build_m5_report.py [out.html]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from svgflow import DataFramePlots, HtmlReport

OUT = Path(__file__).resolve().parents[1] / "data" / "output"


def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(OUT / rel)


def _merge_optional(primary_rel: str, extra_rel: str, key_cols: list[str]) -> pd.DataFrame:
    df = read(primary_rel)
    extra_path = OUT / extra_rel
    if extra_path.exists():
        extra = pd.read_csv(extra_path)
        df = pd.concat([df, extra], ignore_index=True).drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    return df


def main(dest: str = "m5_report.html") -> None:
    report = HtmlReport(
        "OptiStock - M5 experiment report",
        description="Calibration, steady-state service/inventory frontiers, and multi-product newsvendor economics across 9,147 SKUs.",
        numbering="flat",
    )

    kd_path = (
        "experiments_inventory_policies_warmup14_xgb/kings_vs_ddlt_summary.csv"
        if (OUT / "experiments_inventory_policies_warmup14_xgb/kings_vs_ddlt_summary.csv").exists()
        else "experiments_kings_vs_ddlt/kings_vs_ddlt_summary.csv"
    )
    kd = read(kd_path).sort_values("target_quantile")
    nv = read("experiments_newsvendor_cost/newsvendor_cost_summary.csv")

    # 0. Executive Summary narrative & sortable leaderboards
    report.addTab(None, name="Executive summary")
    report.addSection("Pooled Multi-Product Newsvendor Cost Leaderboard (9,147 SKUs)", label="sec:nv")
    report.addText([
        "Across all 140 operational regimes (7 lead-time profiles x 5 economic scenarios x 4 working-capital budgets = 8,400 portfolio simulations), "
        "SBC-routed GPU XGBoost Count + Hurdle (nv_ddlt_xgb_count_hurdle_round) achieves the lowest total operational cost ({ref:tbl:nv-lead}) "
        "and wins 50 of 140 regime cells, while steady-state service/stock frontiers at q = 0.95 are summarized in {ref:tbl:sim-q95}.",
    ])

    cell_cols = ["lead_time_profile", "economic_scenario", "budget_regime"]
    piv_nv = nv.pivot_table(index=cell_cols, columns="policy", values="total_operational_cost")
    cell_winners = piv_nv.idxmin(axis=1).value_counts()
    nv_lead = (
        nv.groupby(["policy", "policy_family"], as_index=False)
        .agg(
            summed_operational_cost=("total_operational_cost", "sum"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_on_hand=("avg_on_hand", "mean"),
            mean_saving_vs_kings_ceil_pct=("cost_saving_pct_vs_kings_ceil", "mean"),
        )
        .sort_values("summed_operational_cost")
        .reset_index(drop=True)
    )
    nv_lead["cells_won_of_140"] = nv_lead["policy"].map(cell_winners).fillna(0).astype(int)
    report.addTable(
        nv_lead,
        caption="Pooled newsvendor operational cost leaderboard across all 140 (lead-time x scenario x budget) cells (9,147 SKUs).",
        label="tbl:nv-lead",
        lines="booktabs",
        formats={
            "summed_operational_cost": "${:,.0f}",
            "mean_fill_rate": "{:.2%}",
            "mean_on_hand": "{:.2f}",
            "mean_saving_vs_kings_ceil_pct": "{:+.2f}%",
            "cells_won_of_140": "{:d}",
        },
    )

    report.addSection("Steady-State Service-Level Simulation Leaderboard (q = 0.95)", label="sec:sim")
    q95 = (
        kd[kd["target_quantile"] == 0.95]
        .groupby(["policy", "policy_family"], as_index=False)
        .agg(
            mean_fill_rate=("fill_rate", "mean"),
            mean_cycle_sl=("cycle_service_level", "mean"),
            mean_on_hand=("avg_on_hand", "mean"),
            total_lost_sales=("total_lost_sales", "sum"),
        )
        .sort_values("mean_fill_rate", ascending=False)
        .reset_index(drop=True)
    )
    report.addTable(
        q95,
        caption="7-profile pooled steady-state inventory performance at target quantile q = 0.95 (warmup_days = 14, 9,147 SKUs).",
        label="tbl:sim-q95",
        lines="booktabs",
        formats={
            "mean_fill_rate": "{:.2%}",
            "mean_cycle_sl": "{:.2%}",
            "mean_on_hand": "{:.2f}",
            "total_lost_sales": "{:,d}",
        },
    )

    # 1. Service / inventory frontier: one titled panel per policy (points = target quantiles)
    kd["quantile_label"] = "q=" + kd["target_quantile"].astype(str)
    kd_keys = ["lead_time_profile", "policy_family", "policy"] if "lead_time_profile" in kd.columns else ["policy_family", "policy"]
    report.addTab(
        DataFramePlots(
            kd,
            legend="auto",
            keys=kd_keys,
            x="avg_on_hand",
            y="fill_rate",
            kind="line+markers",
            dropdowns=len(kd_keys) - 1,
            sharex=True,
            sharey=True,
            columns=2,
            tooltips=["quantile_label", "cycle_service_level", "total_lost_sales", "inventory_turnover"],
            title="{policy}",
            ylabel="fill rate",
            xlabel="avg on-hand units",
            description="9,147 SKUs (warmup_days=14). Each panel is one policy; points are target quantiles 0.80 to 0.99.",
        ),
        name="Fill rate vs stock",
    )

    # 2. Calibration: nominal level vs empirical coverage (PIT)
    cov = _merge_optional(
        "experiments_lead_time/ddlt_pit_coverage.csv",
        "experiments_xgb_count_100sku/ddlt_pit_coverage.csv",
        ["lead_time_profile", "model", "group", "level"],
    )
    cov = cov.assign(ideal=cov["level"])
    report.addTab(
        DataFramePlots(
            cov,
            legend="auto",
            keys=["lead_time_profile", "model", "group"],
            x="level",
            y=["pit_coverage", "ideal"],
            kind="line+markers",
            dropdowns=3,
            sharex=True,
            sharey=True,
            title="DDLT calibration: {group}",
            tooltips=["gap_pp", "wmape"],
        ),
        name="DDLT calibration",
    )

    # 3. PIT histograms (flat = calibrated)
    h = _merge_optional(
        "experiments_lead_time/ddlt_pit_histogram.csv",
        "experiments_xgb_count_100sku/ddlt_pit_histogram.csv",
        ["lead_time_profile", "model", "group", "bin"],
    )
    h["pit_bin"] = (h["lower"] + h["upper"]) / 2
    report.addTab(
        DataFramePlots(
            h,
            legend="auto",
            keys=["lead_time_profile", "model", "group"],
            x="pit_bin",
            y="density",
            kind="bar",
            dropdowns=3,
            sharey=True,
            title="PIT histogram: {group}",
        ),
        name="PIT histograms",
    )

    # 4. Newsvendor economics: x = budget regime (categorical, so 'unconstrained' is kept)
    regimes = ["tightness_65pct", "tightness_80pct", "tightness_95pct", "unconstrained"]
    nv["budget_regime"] = pd.Categorical(nv["budget_regime"], regimes, ordered=True)
    nv = nv.sort_values("budget_regime")
    nv["budget_regime"] = nv["budget_regime"].astype(str)
    keys = ["lead_time_profile", "economic_scenario"]

    # 4a. Total cost, one line per policy
    wide = nv.pivot_table(
        index=keys + ["budget_regime"],
        columns="policy",
        values="total_operational_cost",
        sort=False,
    ).reset_index()
    report.addTab(
        DataFramePlots(
            wide,
            legend="auto",
            keys=keys,
            x="budget_regime",
            y=[c for c in wide.columns if c.startswith("nv_")],
            kind="line+markers",
            dropdowns=2,
            sort_x=False,
            title="Total operational cost: {lead_time_profile} / {economic_scenario}",
            xlabel="budget regime",
            ylabel="cost ($)",
        ),
        name="Newsvendor cost by policy",
    )

    # 4b. Cost composition per policy
    report.addTab(
        DataFramePlots(
            nv,
            legend="auto",
            keys=keys + ["policy"],
            x="budget_regime",
            y=["total_holding_cost", "total_lost_margin_cost", "total_shortage_cost"],
            kind="bar",
            dropdowns=3,
            sort_x=False,
            title="{policy}: {lead_time_profile} / {economic_scenario}",
            xlabel="budget regime",
            ylabel="cost ($)",
            tooltips=["fill_rate", "total_operational_cost"],
        ),
        name="Newsvendor cost breakdown",
    )

    report.save(dest)
    print("wrote", dest)


if __name__ == "__main__":
    main(*sys.argv[1:2])
