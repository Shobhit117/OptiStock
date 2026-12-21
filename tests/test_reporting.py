"""Tests for SvgFlow visualization, HTML report, and slide deck builders in `opti_stock.reporting`."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("svgflow", minversion="1.4.3")

from opti_stock import (
    DiscreteDistribution,
    build_forecast_report,
    build_inventory_policy_report,
    build_newsvendor_report,
    build_optistock_pipeline_flow,
    build_pipeline_report,
    generate_experiment_artifacts,
)


def _assert_no_user_warnings(recorded: list[warnings.WarningMessage]) -> None:
    user_ws = [str(w.message) for w in recorded if issubclass(w.category, UserWarning)]
    assert not user_ws, f"Unexpected SvgFlow UserWarnings: {user_ws}"


def _assert_clean_html_artifact(path: Path) -> None:
    import base64
    import gzip
    import re

    assert path.exists() and path.stat().st_size > 5_000
    raw = path.read_text(encoding="utf-8")
    texts = [raw]
    for m in re.finditer(r"([A-Za-z0-9+/=]{200,})", raw):
        try:
            texts.append(gzip.decompress(base64.b64decode(m.group(1))).decode("utf-8", errors="ignore"))
        except Exception:
            pass
    joined = "\n".join(texts)
    unresolved = re.findall(r"\{(?:ref|cite):[^}]+\}", joined)
    assert not unresolved, f"Unresolved ref/cite tokens in {path}: {unresolved}"
    assert "[?]" not in joined and "??" not in joined, f"Missing reference marker in {path}"
    assert "katex" in raw.lower() and "sf-math" in joined, f"Expected bundled KaTeX math in {path}"
    if '"toc"' in raw:
        # Ensure HTML report section titles (used in the sidebar TOC) do not contain raw KaTeX $...$
        for m_sec in re.finditer(r'"type"\s*:\s*"section"[^}]*"title"\s*:\s*"([^"]*)"', joined):
            assert "$" not in m_sec.group(1), f"KaTeX delimiter found in TOC section title: {m_sec.group(1)!r}"


def test_discrete_distribution_to_svgflow_and_flow() -> None:
    import re
    import xml.etree.ElementTree as ET
    from opti_stock.reporting.labels import POLICY_VISUALS, policy_visual_spec

    dist = DiscreteDistribution.from_parametric("nbinom", (3, 0.45))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        fig = dist.to_svgflow(title="NB2 Demand", show_cdf=True)
        single = dist.to_svgflow(title="NB2 PMF Only", show_cdf=False)
        flow = build_optistock_pipeline_flow()
        svg_fig = fig.toSvg()
        svg_single = single.toSvg()
        svg_flow = flow.toSvg()

    _assert_no_user_warnings(rec)
    assert "<svg" in svg_fig and "NB2 Demand" in svg_fig
    assert "<svg" in svg_single and "NB2 PMF Only" in svg_single
    assert "<svg" in svg_flow and "DDLT" in svg_flow

    # Verify zero bounding-box overlap across all Flow nodes
    root = ET.fromstring(svg_flow)
    boxes: list[tuple[float, float, float, float]] = []
    for el in root.iter():
        if el.tag.endswith("rect") and el.attrib.get("rx"):
            w = float(el.attrib["width"])
            h = float(el.attrib["height"])
            m = re.search(r"translate\(([-\d.]+)\s+([-\d.]+)\)", el.attrib.get("transform", ""))
            if m:
                x0, y0 = float(m.group(1)), float(m.group(2))
                boxes.append((x0, y0, x0 + w, y0 + h))
    assert len(boxes) == 6
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ax0, ay0, ax1, ay1 = boxes[i]
            bx0, by0, bx1, by1 = boxes[j]
            overlaps = (ax0 < bx1 + 20) and (ax1 + 20 > bx0) and (ay0 < by1 + 20) and (ay1 + 20 > by0)
            assert not overlaps, f"Flow nodes {i} and {j} overlap or have <20px clearance: {boxes[i]} vs {boxes[j]}"

    # Verify all 10 newsvendor policies have 10 unique colors
    nv_pols = [p for p in POLICY_VISUALS if p.startswith("nv_")]
    assert len({policy_visual_spec(p)[0] for p in nv_pols}) == len(nv_pols)


def test_forecast_report_and_slides(tmp_path: Path) -> None:
    pd.DataFrame(
        [
            {"model": m, "target": "all_horizons", "quantile": f"q{q}", "quantile_level": q, "wmape": 75.0 + 10 * i, "pinball_wmape": 32.0 + 4 * i}
            for i, m in enumerate(["glm_hurdle", "router_xgb_count_hurdle"])
            for q in (0.10, 0.50, 0.90, 0.95)
        ]
    ).to_csv(tmp_path / "quantile_wmape_summary.csv", index=False)

    pd.DataFrame(
        [
            {
                "model": m, "group": "overall", "target": "all_horizons",
                "crps": 0.45 + 0.05 * i, "pit_mae": 0.03 + 0.01 * i, "pit_ks": 0.04,
                "pit_mean": 0.50, "pit_std": 0.289, "bias_pct": -1.2, "dispersion_ratio": 1.02,
            }
            for i, m in enumerate(["glm_hurdle", "router_xgb_count_hurdle"])
        ]
    ).to_csv(tmp_path / "forecast_pit_summary.csv", index=False)

    pd.DataFrame(
        [
            {
                "lead_time_profile": "short_concentrated", "model": m, "group": "overall",
                "level": lv, "pit_coverage": lv - 0.01 * i, "gap_pp": -1.0 * i,
            }
            for i, m in enumerate(["glm_hurdle", "router_xgb_count_hurdle"])
            for lv in (0.80, 0.90, 0.95)
        ]
    ).to_csv(tmp_path / "ddlt_pit_coverage.csv", index=False)

    pd.DataFrame(
        [
            {
                "lead_time_profile": "short_concentrated", "model": m, "group": "overall",
                "bin": b, "lower": b / 10.0, "upper": (b + 1) / 10.0, "density": 1.0, "density_section_std": 0.04,
            }
            for m in ("glm_hurdle", "router_xgb_count_hurdle")
            for b in range(10)
        ]
    ).to_csv(tmp_path / "ddlt_pit_histogram.csv", index=False)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        rep, sld = build_forecast_report(tmp_path)

    _assert_no_user_warnings(rec)
    _assert_clean_html_artifact(rep)
    assert sld is not None
    _assert_clean_html_artifact(sld)


def test_inventory_and_newsvendor_and_pipeline_reports(tmp_path: Path) -> None:
    inv_dir = tmp_path / "inv"
    inv_dir.mkdir()
    pd.DataFrame(
        [
            {
                "lead_time_profile": lt, "policy": pol, "policy_family": fam,
                "target_quantile": q, "fill_rate": 0.85 + 0.12 * (q - 0.80) / 0.19,
                "cycle_service_level": 0.84 + 0.12 * (q - 0.80) / 0.19,
                "avg_on_hand": 4.0 + 3.0 * (q - 0.80) / 0.19 + (1.0 if "kings" in pol else 0.0),
                "total_lost_sales": 1200,
            }
            for lt in ("short_concentrated", "bimodal_disrupted")
            for pol, fam in (("kings_trailing_ceil", "kings_formula"), ("ddlt_xgb_count_hurdle_round", "ddlt_convolution"))
            for q in (0.80, 0.90, 0.95)
        ]
    ).to_csv(inv_dir / "kings_vs_ddlt_summary.csv", index=False)

    pd.DataFrame(
        [
            {
                "lead_time_profile": lt, "king_policy": "kings_trailing_ceil",
                "ddlt_policy": pol, "king_quantile": 0.95, "pareto_on_hand_saving_pct": sav,
            }
            for lt in ("short_concentrated", "bimodal_disrupted")
            for pol, sav in (("ddlt_xgb_count_hurdle_round", 14.5), ("ddlt_glm_hurdle_round", 9.2))
        ]
    ).to_csv(inv_dir / "kings_vs_ddlt_iso_service.csv", index=False)

    nv_dir = tmp_path / "nv"
    nv_dir.mkdir()
    pd.DataFrame(
        [
            {
                "lead_time_profile": lt, "economic_scenario": sc, "budget_regime": br,
                "policy": pol, "policy_family": fam,
                "total_operational_cost": base_cost,
                "total_holding_cost": base_cost * 0.45,
                "total_lost_margin_cost": base_cost * 0.35,
                "total_shortage_cost": base_cost * 0.20,
                "total_underage_cost": base_cost * 0.55,
                "fill_rate": 0.94, "avg_on_hand": 5.2,
                "cost_saving_pct_vs_kings_ceil": 0.0 if "kings" in pol else 6.5,
            }
            for lt in ("short_concentrated", "bimodal_disrupted")
            for sc in ("retail_realistic", "high_contrast_portfolio")
            for br in ("tightness_80pct", "unconstrained")
            for pol, fam, base_cost in (
                ("nv_kings_ceil", "pure_kings", 240_000.0),
                ("nv_ddlt_xgb_count_hurdle_round", "xgb_count_hurdle_ddlt", 224_400.0),
            )
        ]
    ).to_csv(nv_dir / "newsvendor_cost_summary.csv", index=False)

    pipe_dir = tmp_path / "pipe"
    pipe_dir.mkdir()
    pd.DataFrame(
        [{"store_id": "CA_1", "pred": 1000, "actual": 1050, "under_diff": 80, "over_diff": 30, "abs_diff": 110, "wmape": 10.48, "under_wmape": 7.62, "over_wmape": 2.86}]
    ).to_csv(pipe_dir / "wmape_store.csv", index=False)
    pd.DataFrame(
        [{"model": "glm", "store_id": "CA_1", "fill_rate": 0.955, "cycle_service_level": 0.942, "avg_on_hand": 5.4, "inventory_turnover": 4.2, "total_lost_sales": 320, "total_profit": 48500.0, "profit_margin_pct": 31.2}]
    ).to_csv(pipe_dir / "decision_benchmark.csv", index=False)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        inv_files = generate_experiment_artifacts(inv_dir)
        nv_files = generate_experiment_artifacts(nv_dir)
        pipe_rep = build_pipeline_report(pipe_dir)

    _assert_no_user_warnings(rec)
    assert len(inv_files) == 2
    for p in (*inv_files, *nv_files, pipe_rep):
        _assert_clean_html_artifact(p)
