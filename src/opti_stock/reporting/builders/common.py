"""Shared LaTeX equations, CSV loaders, and leaderboard table summary helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from opti_stock.reporting.labels import (
    fmt_lead_time,
    fmt_model,
    fmt_policy,
    fmt_policy_family,
    is_kings_baseline,
)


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
