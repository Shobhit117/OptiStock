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


def main(dest: str = "m5_report.html") -> None:
    report = HtmlReport("OptiStock - M5 experiment report",
                        description="Calibration, service/inventory trade-offs and newsvendor economics.",
                        numbering="flat")

    # 1. Service / inventory frontier: one titled panel per policy (points = target quantiles)
    kd = read("experiments_kings_vs_ddlt/kings_vs_ddlt_summary.csv").sort_values("target_quantile")
    kd["quantile_label"] = "q=" + kd["target_quantile"].astype(str)
    report.addTab(
        DataFramePlots(kd, legend="auto", keys=["policy_family", "policy"], x="avg_on_hand", y="fill_rate",
                       kind="line+markers", dropdowns=1, sharex=True, sharey=True, columns=2,
                       tooltips=["quantile_label", "cycle_service_level", "inventory_turnover"],
                       title="{policy}", ylabel="fill rate", xlabel="avg on-hand units",
                       description="Each panel is one policy; points are target quantiles 0.80 to 0.99."),
        name="Fill rate vs stock")

    # 2. Calibration: nominal level vs empirical coverage (PIT)
    cov = read("experiments_lead_time/ddlt_pit_coverage.csv")
    cov = cov.assign(ideal=cov["level"])
    report.addTab(
        DataFramePlots(cov, legend="auto", keys=["lead_time_profile", "model", "group"], x="level",
                       y=["pit_coverage", "ideal"], kind="line+markers", dropdowns=3,
                       sharex=True, sharey=True, title="DDLT calibration: {group}",
                       tooltips=["gap_pp", "wmape"]),
        name="DDLT calibration")

    # 3. PIT histograms (flat = calibrated)
    h = read("experiments_lead_time/ddlt_pit_histogram.csv")
    h["pit_bin"] = (h["lower"] + h["upper"]) / 2
    report.addTab(
        DataFramePlots(h, legend="auto", keys=["lead_time_profile", "model", "group"], x="pit_bin", y="density",
                       kind="bar", dropdowns=3, sharey=True, title="PIT histogram: {group}"),
        name="PIT histograms")

    # 4. Newsvendor economics: x = budget regime (categorical, so 'unconstrained' is kept)
    nv = read("experiments_newsvendor_cost/newsvendor_cost_summary.csv")
    regimes = ["tightness_65pct", "tightness_80pct", "tightness_95pct", "unconstrained"]
    nv["budget_regime"] = pd.Categorical(nv["budget_regime"], regimes, ordered=True)
    nv = nv.sort_values("budget_regime")
    nv["budget_regime"] = nv["budget_regime"].astype(str)
    keys = ["lead_time_profile", "economic_scenario"]

    # 4a. Total cost, one line per policy
    wide = nv.pivot_table(index=keys + ["budget_regime"], columns="policy",
                          values="total_operational_cost", sort=False).reset_index()
    report.addTab(
        DataFramePlots(wide, legend="auto", keys=keys, x="budget_regime", y=[c for c in wide.columns if c.startswith("nv_")],
                       kind="line+markers", dropdowns=2, sort_x=False,
                       title="Total operational cost: {lead_time_profile} / {economic_scenario}",
                       xlabel="budget regime", ylabel="cost ($)"),
        name="Newsvendor cost by policy")

    # 4b. Cost composition per policy
    report.addTab(
        DataFramePlots(nv, legend="auto", keys=keys + ["policy"], x="budget_regime",
                       y=["total_holding_cost", "total_lost_margin_cost", "total_shortage_cost"],
                       kind="bar", dropdowns=3, sort_x=False,
                       title="{policy}: {lead_time_profile} / {economic_scenario}",
                       xlabel="budget regime", ylabel="cost ($)", tooltips=["fill_rate", "total_operational_cost"]),
        name="Newsvendor cost breakdown")

    report.save(dest)
    print("wrote", dest)


if __name__ == "__main__":
    main(*sys.argv[1:2])




