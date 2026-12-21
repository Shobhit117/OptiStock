"""
Hierarchical synthetic retail unit-economics and working-capital budget generator (`inventory/economics.py`).

What this module does
---------------------
Generates realistic, causally calibrated SKU-store unit economics and scale-free store budgets
for multi-product newsvendor optimization (:mod:`opti_stock.inventory.newsvendor`)
and multi-period replenishment simulation (:mod:`opti_stock.inventory.simulation`)
when true retailer cost accounting is unobserved (as in the M5 Walmart dataset):

1. **Real Dynamic Price Anchor (`sell_price`)**:
   Preserves M5's observed weekly store-SKU selling prices dynamically at decision and simulation
   time while calibrating wholesale `purchase_cost` causally from each SKU's training-window
   reference price (`sell_price_ref`), so temporary retail rollbacks naturally compress margins
   rather than artificially reducing wholesale procurement cost.
2. **Multi-Period Newsvendor <-> Base-Stock Simulation Cost Alignment**:
   Bridges single-period newsvendor salvage valuation with multi-period carry-over inventory
   holding cost by setting per-cycle effective salvage value:
   ``salvage_value = max(0, purchase_cost - unit_holding_cost * cycle_time)``.
   Substituting this into :func:`solve_multi_product_newsvendor` yields the shadow-price
   critical fractile:
   ``alpha_i(k) = ((p_{i,t} - c_i + b_i) - k * c_i) / ((p_{i,t} - c_i + b_i) + h_i * R)``,
   aligning unconstrained targets (`k = 0`) and capital-rationed targets (`k > 0`) directly
   with multi-period holding (`h_i`) and stockout (`(p_{i,t} - c_i) + b_i`) costs.
3. **Retail-Grounded Hierarchical Structure**:
   Models department-level Beta gross-margin priors (`FOODS`, `HOUSEHOLD`, `HOBBIES`),
   within-department *"Turns vs. Earns"* negative velocity-margin rank coupling, perishable vs.
   durable daily holding/shrinkage/space costs, A-item basket-abandonment goodwill penalties,
   and cross-store SKU cost consistency with small state-level logistics jitter.
4. **Five Experimental Economic Scenarios & Scale-Free Causal Budgets**:
   Provides five structured scenarios (`homogeneous_control`, `retail_realistic`,
   `perishable_high_holding`, `service_critical_high_penalty`, `high_contrast_portfolio`)
   crossed with a dimensionless budget tightness grid ``beta in {inf, 0.95, 0.80, 0.65}``
   calibrated causally from training-window empirical lead-time demand so all competing
   forecasting models face the exact same dollar budget ``B_s(beta)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.time_granularity import TimeGranularity, parse_time_granularity
from opti_stock.time_series import classify_demand_regimes

logger = logging.getLogger(__name__)

ECONOMIC_SCENARIOS: tuple[str, ...] = (
    "homogeneous_control",
    "retail_realistic",
    "perishable_high_holding",
    "service_critical_high_penalty",
    "high_contrast_portfolio",
)

DEFAULT_BUDGET_TIGHTNESS_GRID: tuple[float, ...] = (
    float("inf"),
    0.95,
    0.80,
    0.65,
)

UNCONSTRAINED_BUDGET_SENTINEL: float = 1e12


@dataclass(frozen=True)
class DepartmentEconPrior:
    """
    Department-level priors for gross margin, daily holding/shrinkage/space rate, and goodwill penalty.

    Attributes
    ----------
    margin_low, margin_high : float
        Support bounds ``[m_min, m_max]`` for baseline SKU gross margin ``(p_ref - c) / p_ref``.
    margin_alpha, margin_beta : float
        Shape parameters of the Beta distribution rescaled onto ``[margin_low, margin_high]``.
    holding_daily_low, holding_daily_high : float
        Bounds for total daily holding rate ``h_i / c_i`` (combining capital cost, scarce retail
        shelf/backroom space opportunity cost, handling, shrinkage, spoilage, and obsolescence).
    goodwill_low, goodwill_high : float
        Bounds for baseline lost-goodwill shortage penalty rate ``b_i / p_ref`` (on top of lost
        gross margin ``p - c``).
    """

    margin_low: float
    margin_high: float
    margin_alpha: float
    margin_beta: float
    holding_daily_low: float
    holding_daily_high: float
    goodwill_low: float
    goodwill_high: float
    perishable_prob: float = 0.0
    shelf_life_days_low: int = 0
    shelf_life_days_high: int = 0
    exp_salvage_low: float = 0.0
    exp_salvage_high: float = 0.20


# Calibrated to US big-box / supermarket category hierarchy (M5 departments + generic fallback):
DEFAULT_DEPARTMENT_PRIORS: dict[str, DepartmentEconPrior] = {
    # Refrigerated / prepared / perishable foods: moderate margin, high daily spoilage & short 3-12d shelf life
    "FOODS_1": DepartmentEconPrior(0.25, 0.35, 2.5, 2.5, 0.025, 0.065, 0.08, 0.20, 0.90, 3, 12, 0.00, 0.15),
    # Specialty / chilled / frozen / packaged foods: moderate margin, medium 10-45d shelf life (spans conv + CLT)
    "FOODS_2": DepartmentEconPrior(0.24, 0.34, 2.5, 2.5, 0.018, 0.045, 0.10, 0.22, 0.55, 10, 45, 0.05, 0.25),
    # High-velocity staple grocery (bakery/dairy/produce + pantry): 5-28d shelf life on perishables
    "FOODS_3": DepartmentEconPrior(0.20, 0.29, 2.5, 3.0, 0.020, 0.055, 0.16, 0.34, 0.65, 5, 28, 0.00, 0.20),
    # Higher-ticket toys, sporting & hobby goods: durable non-perishable
    "HOBBIES_1": DepartmentEconPrior(0.38, 0.55, 2.5, 2.2, 0.022, 0.055, 0.03, 0.12, 0.00, 0, 0, 0.00, 0.00),
    # Seasonal / craft / novelty long-tail items: mostly durable with 15% short-lifecycle fad goods (21-60d)
    "HOBBIES_2": DepartmentEconPrior(0.42, 0.58, 2.5, 2.0, 0.035, 0.085, 0.00, 0.08, 0.15, 21, 60, 0.15, 0.40),
    # Fast-moving household consumables (paper, cleaning): mostly durable with 5% dated chemical/battery items
    "HOUSEHOLD_1": DepartmentEconPrior(0.25, 0.35, 2.5, 2.5, 0.014, 0.035, 0.14, 0.28, 0.05, 45, 90, 0.20, 0.45),
    # Durable household hardware & storage: non-perishable
    "HOUSEHOLD_2": DepartmentEconPrior(0.34, 0.48, 2.5, 2.5, 0.018, 0.045, 0.05, 0.15, 0.00, 0, 0, 0.00, 0.00),
    # Fallback prior when dept_id is absent or outside M5's 7 departments:
    "DEFAULT": DepartmentEconPrior(0.26, 0.44, 2.5, 2.5, 0.018, 0.050, 0.06, 0.20, 0.35, 7, 35, 0.05, 0.25),
}


@dataclass(frozen=True)
class EconomicScenarioSpec:
    """
    Hyperparameters governing one synthetic economic scenario ("worldview").
    """

    name: str
    description: str
    margin_shift: float = 0.0
    velocity_margin_tilt: float = 0.06
    holding_multiplier: float = 1.0
    intermittent_holding_boost: float = 1.25
    goodwill_multiplier: float = 1.0
    velocity_goodwill_boost: float = 1.45
    state_cost_jitter_std: float = 0.012
    homogeneous_fractile: float | None = None
    bimodal_contrast: bool = False
    shelf_life_multiplier: float = 1.0
    perishable_prob_multiplier: float = 1.0
    homogeneous_shelf_life_days: int = 7


SCENARIO_SPECS: dict[str, EconomicScenarioSpec] = {
    "homogeneous_control": EconomicScenarioSpec(
        name="homogeneous_control",
        description=(
            "Controlled ablation baseline: identical baseline gross margin%, holding rate%, and "
            "goodwill penalty% across all SKUs so reference unconstrained critical fractiles equal 0.90."
        ),
        velocity_margin_tilt=0.0,
        holding_multiplier=1.0,
        intermittent_holding_boost=1.0,
        goodwill_multiplier=1.0,
        velocity_goodwill_boost=1.0,
        state_cost_jitter_std=0.0,
        homogeneous_fractile=0.90,
    ),
    "retail_realistic": EconomicScenarioSpec(
        name="retail_realistic",
        description=(
            "Empirical multi-category retail benchmark: department Beta margins, 'Turns vs. Earns' "
            "velocity-margin tilt, higher perishable FOODS / intermittent HOBBIES holding rates, "
            "and A-item basket-abandonment goodwill penalties (implied alpha_0 ~ 0.85 - 0.97)."
        ),
        margin_shift=0.0,
        velocity_margin_tilt=0.06,
        holding_multiplier=1.65,
        intermittent_holding_boost=1.35,
        goodwill_multiplier=1.0,
        velocity_goodwill_boost=1.50,
        state_cost_jitter_std=0.012,
    ),
    "perishable_high_holding": EconomicScenarioSpec(
        name="perishable_high_holding",
        description=(
            "Overage / spoilage stress test: 2.8x daily spoilage and shelf-holding rates with "
            "minimal goodwill penalties (implied alpha_0 ~ 0.68 - 0.88), penalizing over-forecasting "
            "and discrete +1 ceiling dead-stock bloat."
        ),
        margin_shift=-0.03,
        velocity_margin_tilt=0.04,
        holding_multiplier=2.80,
        intermittent_holding_boost=1.40,
        goodwill_multiplier=0.20,
        velocity_goodwill_boost=1.20,
        state_cost_jitter_std=0.012,
        shelf_life_multiplier=0.60,
        perishable_prob_multiplier=1.35,
    ),
    "service_critical_high_penalty": EconomicScenarioSpec(
        name="service_critical_high_penalty",
        description=(
            "Upper-tail stockout stress test: elevated gross margins, 1.45x customer walk-away "
            "penalties, and lean holding rates (implied alpha_0 ~ 0.94 - 0.99), stressing 94th-99th "
            "percentile DDLT tail calibration."
        ),
        margin_shift=0.05,
        velocity_margin_tilt=0.05,
        holding_multiplier=0.85,
        intermittent_holding_boost=1.10,
        goodwill_multiplier=1.45,
        velocity_goodwill_boost=1.50,
        state_cost_jitter_std=0.012,
        shelf_life_multiplier=1.35,
        perishable_prob_multiplier=0.85,
    ),
    "high_contrast_portfolio": EconomicScenarioSpec(
        name="high_contrast_portfolio",
        description=(
            "Capital-allocation stress test: bimodal SKU portfolio mixing low-margin, high-holding "
            "commodity SKUs against high-margin, high-penalty flagship SKUs (implied alpha_0 ~ 0.70 - 0.98) "
            "to maximize differentiation under tight shared budgets."
        ),
        margin_shift=0.0,
        velocity_margin_tilt=0.04,
        holding_multiplier=1.0,
        intermittent_holding_boost=1.25,
        goodwill_multiplier=1.0,
        velocity_goodwill_boost=1.40,
        state_cost_jitter_std=0.015,
        bimodal_contrast=True,
    ),
}


@dataclass
class EconomicScenarioBundle:
    """
    Container holding generated SKU-store unit economics, causal store budgets, and diagnostics.

    Attributes
    ----------
    scenario : str
        Scenario identifier from :data:`ECONOMIC_SCENARIOS`.
    seed : int
        Random seed used for deterministic parameter generation.
    cycle_time : int
        Replenishment review period ``R`` used to compute ``salvage_value``.
    sku_economics_df : pd.DataFrame
        Per-``(store_id, item_id)`` unit-economic parameters and implied reference critical fractiles.
    store_budgets_df : pd.DataFrame
        Model-independent causal working-capital budgets per ``(store_id, budget_tightness)``.
    summary_df : pd.DataFrame
        Diagnostic distribution summary overall, by ``cat_id``, and by ``demand_regime_name``.
    """

    scenario: str
    seed: int
    cycle_time: int
    sku_economics_df: pd.DataFrame
    store_budgets_df: pd.DataFrame
    summary_df: pd.DataFrame
    freq: str = "D"
    include_shelf_life: bool = False
    holding_horizon: str = "review"

    def get_store_budget(self, store_id: str, budget_tightness: float = float("inf")) -> float:
        """
        Look up the dollar budget ``B_s(beta)`` for ``store_id`` at ``budget_tightness``.
        Returns :data:`UNCONSTRAINED_BUDGET_SENTINEL` when ``budget_tightness`` is infinite.
        """
        if np.isinf(budget_tightness):
            return float(UNCONSTRAINED_BUDGET_SENTINEL)
        sub = self.store_budgets_df[self.store_budgets_df["store_id"] == store_id]
        if sub.empty:
            raise KeyError(f"Store '{store_id}' not found in store_budgets_df.")
        finite_sub = sub[np.isfinite(sub["budget_tightness"])]
        if not finite_sub.empty:
            match = finite_sub[np.isclose(finite_sub["budget_tightness"], float(budget_tightness), atol=1e-6)]
            if not match.empty:
                return float(match["budget_amount"].iloc[0])
        ref_b = float(sub["reference_budget"].iloc[0])
        return round(float(budget_tightness) * ref_b, 2)

    def attach_to_panel(
        self,
        df: pd.DataFrame,
        prices_df: pd.DataFrame | None = None,
        cycle_time: int | None = None,
        price_is_log1p: bool = False,
        period_col: str = "day",
        include_shelf_life: bool | None = None,
        holding_horizon: str | None = None,
    ) -> pd.DataFrame:
        """
        Attach this scenario's unit economics and dynamic selling prices onto a panel DataFrame.
        """
        return attach_dynamic_economics(
            df=df,
            econ_df=self.sku_economics_df,
            prices_df=prices_df,
            cycle_time=self.cycle_time if cycle_time is None else int(cycle_time),
            price_is_log1p=price_is_log1p,
            period_col=period_col,
            include_shelf_life=self.include_shelf_life if include_shelf_life is None else bool(include_shelf_life),
            holding_horizon=self.holding_horizon if holding_horizon is None else str(holding_horizon),
        )


def _resolve_expected_lead_times(
    items_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float,
    lead_time_keys: list[str] | None = None,
) -> np.ndarray:
    """Compute per-item expected lead time ``E[L_i]`` for causal reference budget calibration."""
    n = len(items_df)
    if isinstance(lead_time, (int, float, np.integer, np.floating)):
        return np.full(n, max(0.0, float(lead_time)), dtype=np.float64)

    def _dist_mean(d: DiscreteDistribution) -> float:
        sup = d.min + np.arange(len(d.pmf), dtype=np.float64) * d.bin_size
        return float(np.dot(sup, d.pmf))

    if isinstance(lead_time, DiscreteDistribution) or not lead_time_keys:
        d = lead_time if isinstance(lead_time, DiscreteDistribution) else next(iter(lead_time.values()))
        return np.full(n, _dist_mean(d), dtype=np.float64)

    valid_keys = [k for k in lead_time_keys if k in items_df.columns]
    if not valid_keys:
        d = next(iter(lead_time.values()))
        return np.full(n, _dist_mean(d), dtype=np.float64)

    mean_map: dict[Any, float] = {}
    for k, d in lead_time.items():
        m = _dist_mean(d)
        mean_map[k] = m
        mean_map[str(k)] = m
    fallback = next(iter(mean_map.values()))

    out = np.empty(n, dtype=np.float64)
    if len(valid_keys) == 1:
        for idx, val in enumerate(items_df[valid_keys[0]].to_numpy()):
            out[idx] = mean_map.get(val, mean_map.get(str(val), fallback))
    else:
        for idx, row_vals in enumerate(items_df[valid_keys].itertuples(index=False, name=None)):
            out[idx] = mean_map.get(row_vals, mean_map.get(str(row_vals), fallback))
    return out


def _slice_trailing_budget_window(
    df: pd.DataFrame,
    period_col: str,
    budget_window: int,
) -> pd.DataFrame:
    """Return rows in the trailing `max(2, budget_window)` periods for integer or timestamp `period_col`."""
    win = max(2, int(budget_window))
    p_ser = df[period_col]
    if pd.api.types.is_integer_dtype(p_ser.dtype):
        min_period = int(p_ser.max()) - win + 1
    else:
        uniq_p = np.sort(p_ser.dropna().unique())
        min_period = uniq_p[max(0, len(uniq_p) - win)]
    return df[p_ser >= min_period]


def _filter_up_to_period(df: pd.DataFrame, period_col: str, cutoff: Any) -> pd.DataFrame:
    """Filter `df[period_col] <= cutoff` safely across integer, datetime64, and general ordered period types."""
    col = df[period_col]
    if pd.api.types.is_datetime64_any_dtype(col.dtype):
        cutoff_val = pd.Timestamp(cutoff)
    elif pd.api.types.is_integer_dtype(col.dtype) and not isinstance(cutoff, pd.Timestamp):
        cutoff_val = int(cutoff)
    else:
        cutoff_val = cutoff
    return df[col <= cutoff_val]


def _compute_causal_reference_budgets(
    sales_train_df: pd.DataFrame,
    sku_econ_df: pd.DataFrame,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float,
    lead_time_keys: list[str] | None,
    cycle_time: int,
    budget_window: int,
    budget_tightness_grid: tuple[float, ...] | list[float],
    period_col: str = "day",
    var_col: str = "demand",
) -> pd.DataFrame:
    """
    Calibrate model-independent store reference budgets ``B_ref`` strictly on trailing training demand.

    For each ``(store_id, item_id)``, computes rolling ``M_i = max(1, round(E[L_i] + R))``-period
    exposure demand sums over the last ``budget_window`` training periods, evaluates the empirical
    quantile at the item's unconstrained critical fractile ``alpha_i(0)``, and sums
    ``purchase_cost * q_ref`` per store.
    """
    recent = _slice_trailing_budget_window(sales_train_df, period_col, budget_window)[
        ["store_id", "item_id", period_col, var_col]
    ].copy()

    econ_work = sku_econ_df.copy().reset_index(drop=True)
    exp_lt = _resolve_expected_lead_times(econ_work, lead_time=lead_time, lead_time_keys=lead_time_keys)
    exposure_periods = np.maximum(1, np.rint(exp_lt + float(cycle_time)).astype(np.int64))
    econ_work["_exposure_periods"] = exposure_periods

    periods_sorted = np.sort(recent[period_col].unique())
    n_periods = len(periods_sorted)
    period_to_col = pd.Series(np.arange(n_periods, dtype=np.int64), index=periods_sorted)

    item_keys = econ_work[["store_id", "item_id"]].copy()
    item_keys["_row_idx"] = np.arange(len(econ_work), dtype=np.int64)
    merged = recent.merge(item_keys, on=["store_id", "item_id"], how="inner")

    dem_mat = np.zeros((len(econ_work), n_periods), dtype=np.float64)
    if not merged.empty and n_periods > 0:
        r_idx = merged["_row_idx"].to_numpy(dtype=np.int64)
        c_idx = period_to_col.reindex(merged[period_col]).to_numpy(dtype=np.int64)
        vals = np.maximum(0.0, merged[var_col].fillna(0.0).to_numpy(dtype=np.float64))
        dem_mat[r_idx, c_idx] = vals

    csum = np.zeros((len(econ_work), n_periods + 1), dtype=np.float64)
    np.cumsum(dem_mat, axis=1, out=csum[:, 1:])

    alphas = np.clip(econ_work["unconstrained_crit_fractile"].to_numpy(dtype=np.float64), 0.0, 1.0)
    q_ref = np.zeros(len(econ_work), dtype=np.int64)

    for m_len in np.unique(exposure_periods):
        mask = exposure_periods == m_len
        idx_rows = np.flatnonzero(mask)
        eff_m = int(min(int(m_len), max(1, n_periods)))
        # Rolling eff_m-period sums across trailing training window: shape (len(idx_rows), n_windows)
        win_sums = csum[idx_rows, eff_m:] - csum[idx_rows, :-eff_m]
        if int(m_len) > eff_m and eff_m > 0:
            win_sums = win_sums * (float(m_len) / float(eff_m))
        win_sorted = np.sort(win_sums, axis=1)
        n_win = win_sorted.shape[1]
        # Ceiling order-statistic index matching DiscreteDistribution.quantile(alpha)
        k_pos = np.clip(np.ceil(alphas[idx_rows] * n_win).astype(np.int64) - 1, 0, max(0, n_win - 1))
        q_vals = np.ceil(win_sorted[np.arange(len(idx_rows)), k_pos]).astype(np.int64)
        q_ref[idx_rows] = np.maximum(0, q_vals)

    econ_work["ref_target_units"] = q_ref
    econ_work["ref_target_spend"] = econ_work["purchase_cost"].to_numpy(dtype=np.float64) * q_ref
    econ_work["ref_cycle_cogs"] = (
        econ_work["purchase_cost"].to_numpy(dtype=np.float64)
        * econ_work["train_mean_demand"].to_numpy(dtype=np.float64)
        * (exp_lt + float(cycle_time))
    )

    budget_rows: list[dict[str, Any]] = []
    for store_id, grp in econ_work.groupby("store_id", observed=True):
        ref_budget = float(grp["ref_target_spend"].sum())
        cycle_cogs = float(grp["ref_cycle_cogs"].sum())
        n_skus = int(len(grp))
        ref_units = int(grp["ref_target_units"].sum())
        for beta in budget_tightness_grid:
            beta_f = float(beta)
            is_unconstrained = bool(np.isinf(beta_f))
            b_amt = float(UNCONSTRAINED_BUDGET_SENTINEL) if is_unconstrained else round(beta_f * ref_budget, 2)
            label = "unconstrained" if is_unconstrained else f"tightness_{int(round(beta_f * 100)):02d}pct"
            budget_rows.append(
                {
                    "store_id": str(store_id),
                    "economic_scenario": str(grp["economic_scenario"].iloc[0]),
                    "econ_seed": int(grp["econ_seed"].iloc[0]),
                    "budget_regime": label,
                    "budget_tightness": beta_f,
                    "is_unconstrained": is_unconstrained,
                    "budget_amount": b_amt,
                    "reference_budget": round(ref_budget, 2),
                    "expected_cycle_cogs": round(cycle_cogs, 2),
                    "n_skus": n_skus,
                    "reference_total_units": ref_units,
                }
            )
    return pd.DataFrame(budget_rows)


def summarize_economic_scenario(sku_econ_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a diagnostic summary table of unit economics overall, by ``cat_id``, and by ``demand_regime_name``.
    """
    slices: list[tuple[str, str, pd.DataFrame]] = [("overall", "ALL", sku_econ_df)]
    if "cat_id" in sku_econ_df.columns:
        for cat, g in sku_econ_df.groupby("cat_id", observed=True):
            slices.append(("cat_id", str(cat), g))
    if "demand_regime_name" in sku_econ_df.columns:
        for reg, g in sku_econ_df.groupby("demand_regime_name", observed=True):
            slices.append(("demand_regime", str(reg), g))

    rows: list[dict[str, Any]] = []
    for group_type, group_val, g in slices:
        if g.empty:
            continue
        cf = g["unconstrained_crit_fractile"].to_numpy(dtype=np.float64)
        p_rate_col = "period_holding_rate" if "period_holding_rate" in g.columns else "daily_holding_rate"
        row_dict: dict[str, Any] = {
            "economic_scenario": str(g["economic_scenario"].iloc[0]),
            "econ_seed": int(g["econ_seed"].iloc[0]),
            "group_type": group_type,
            "group_value": group_val,
            "n_sku_stores": int(len(g)),
            "sell_price_ref_median": round(float(g["sell_price_ref"].median()), 3),
            "purchase_cost_median": round(float(g["purchase_cost"].median()), 3),
            "gross_margin_mean": round(float(g["gross_margin_ref"].mean()), 4),
            "gross_margin_std": round(float(g["gross_margin_ref"].std(ddof=0)), 4),
            "period_holding_rate_mean": round(float(g[p_rate_col].mean()), 6),
            "daily_holding_rate_mean": round(float(g["daily_holding_rate"].mean()), 4),
            "unit_holding_cost_mean": round(float(g["unit_holding_cost"].mean()), 4),
            "shortage_penalty_mean": round(float(g["shortage_penalty"].mean()), 4),
            "crit_fractile_min": round(float(np.min(cf)), 4),
            "crit_fractile_p05": round(float(np.quantile(cf, 0.05)), 4),
            "crit_fractile_median": round(float(np.median(cf)), 4),
            "crit_fractile_mean": round(float(np.mean(cf)), 4),
            "crit_fractile_p95": round(float(np.quantile(cf, 0.95)), 4),
            "crit_fractile_max": round(float(np.max(cf)), 4),
        }
        if "shelf_life_periods" in g.columns:
            sl_p = g["shelf_life_periods"].to_numpy(dtype=np.int64)
            per_mask = sl_p > 0
            row_dict["perishable_sku_fraction"] = round(float(np.mean(per_mask)), 4)
            row_dict["perishable_shelf_life_median"] = (
                round(float(np.median(sl_p[per_mask])), 2) if np.any(per_mask) else 0.0
            )
        rows.append(row_dict)
    return pd.DataFrame(rows)


def validate_economic_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """
    Validate that an economic or decision DataFrame satisfies all solver and simulator invariants.

    Checks
    ------
    1. Required columns present (`sell_price` or `sell_price_ref`, `purchase_cost`, `shortage_penalty`, `salvage_value`).
    2. Strictly positive `sell_price` and `purchase_cost`.
    3. Non-negative `shortage_penalty` and `unit_holding_cost` (if present).
    4. Strict inequality ``0 <= salvage_value < purchase_cost`` required by :func:`solve_multi_product_newsvendor`.
    5. Positive critical-fractile denominator ``sell_price - salvage_value + shortage_penalty > 0``.
    """
    price_col = "sell_price" if "sell_price" in df.columns else "sell_price_ref"
    required = [price_col, "purchase_cost", "shortage_penalty", "salvage_value"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required economic columns: {missing}")

    p = df[price_col].to_numpy(dtype=np.float64)
    c = df["purchase_cost"].to_numpy(dtype=np.float64)
    b = df["shortage_penalty"].to_numpy(dtype=np.float64)
    v = df["salvage_value"].to_numpy(dtype=np.float64)

    if np.any(~np.isfinite(p)) or np.any(p <= 0.0):
        raise ValueError(f"Column '{price_col}' must be finite and strictly positive.")
    if np.any(~np.isfinite(c)) or np.any(c <= 0.0):
        raise ValueError("Column 'purchase_cost' must be finite and strictly positive.")
    if np.any(~np.isfinite(b)) or np.any(b < 0.0):
        raise ValueError("Column 'shortage_penalty' must be finite and non-negative.")
    if np.any(~np.isfinite(v)) or np.any(v >= c):
        raise ValueError("Column 'salvage_value' must be finite and strictly less than 'purchase_cost' on every row.")

    denom = p - v + b
    if np.any(denom <= 0.0):
        raise ValueError("Critical fractile denominator (sell_price - salvage_value + shortage_penalty) must be > 0.")

    if "unit_holding_cost" in df.columns:
        h = df["unit_holding_cost"].to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(h)) or np.any(h < 0.0):
            raise ValueError("Column 'unit_holding_cost' must be finite and non-negative.")

    loss_leader_frac = float(np.mean(p < c))
    return {
        "n_rows": int(len(df)),
        "valid": True,
        "loss_leader_row_fraction": round(loss_leader_frac, 6),
        "min_sell_price": float(np.min(p)),
        "min_purchase_cost": float(np.min(c)),
        "max_salvage_to_cost_ratio": float(np.max(v / c)),
    }


def _prepare_causal_inputs(
    sales_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    train_end_period: Any,
    budget_window: int,
    price_is_log1p: bool,
    period_col: str,
    var_col: str,
    freq: str | TimeGranularity = "D",
    *,
    train_end_day: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Precompute causal training SKU-store statistics, SKU-level summary, and trailing demand slice
    once so multi-scenario / multi-seed suites avoid redundant million-row aggregations.
    """
    eff_cutoff = train_end_day if train_end_day is not None else train_end_period
    sales_train = (
        _filter_up_to_period(sales_df, period_col, eff_cutoff)
        if eff_cutoff is not None
        else sales_df
    )
    if sales_train.empty:
        raise ValueError("No training demand rows available after applying 'train_end_period'.")

    prices_work = prices_df
    if price_is_log1p:
        prices_work = prices_df.copy()
        prices_work["sell_price"] = np.expm1(prices_work["sell_price"].to_numpy(dtype=np.float64))
    if eff_cutoff is not None and period_col in prices_work.columns:
        prices_train = _filter_up_to_period(prices_work, period_col, eff_cutoff)
        if prices_train.empty:
            prices_train = prices_work
    else:
        prices_train = prices_work

    regime_df = classify_demand_regimes(
        sales_train,
        ts_id_cols=["store_id", "item_id"],
        period_col=period_col,
        var_col=var_col,
        freq=freq,
    )
    mean_dem = (
        sales_train.groupby(["store_id", "item_id"], observed=True, as_index=False)[var_col]
        .mean()
        .rename(columns={var_col: "train_mean_demand"})
    )

    meta_cols = [c for c in ("store_id", "item_id", "dept_id", "cat_id", "state_id") if c in sales_train.columns]
    sku_meta = sales_train[meta_cols].drop_duplicates(subset=["store_id", "item_id"]).copy()
    for c in meta_cols:
        if isinstance(sku_meta[c].dtype, pd.CategoricalDtype):
            sku_meta[c] = sku_meta[c].astype(str)
    if "dept_id" not in sku_meta.columns:
        sku_meta["dept_id"] = "DEFAULT"
    if "cat_id" not in sku_meta.columns:
        sku_meta["cat_id"] = sku_meta["dept_id"].astype(str).str.split("_").str[0]
    if "state_id" not in sku_meta.columns:
        sku_meta["state_id"] = sku_meta["store_id"].astype(str).str.split("_").str[0]

    base_df = (
        sku_meta.merge(mean_dem, on=["store_id", "item_id"], how="left")
        .merge(
            regime_df[["store_id", "item_id", "zero_rate", "velocity_tier", "demand_regime", "demand_regime_name"]],
            on=["store_id", "item_id"],
            how="left",
        )
        .sort_values(["store_id", "item_id"], ignore_index=True)
    )
    base_df["train_mean_demand"] = base_df["train_mean_demand"].fillna(0.0)

    pos_prices = prices_train[prices_train["sell_price"] > 0.0]
    if pos_prices.empty:
        raise ValueError("No positive 'sell_price' values found in 'prices_df'.")

    store_item_price = (
        pos_prices.groupby(["store_id", "item_id"], observed=True, as_index=False)["sell_price"]
        .agg(sell_price_ref="median", sell_price_train_min="min")
    )
    item_price_fallback = (
        pos_prices.groupby("item_id", observed=True, as_index=False)["sell_price"]
        .agg(_item_p_ref="median", _item_p_min="min")
    )
    global_p_med = float(pos_prices["sell_price"].median())

    base_df = base_df.merge(store_item_price, on=["store_id", "item_id"], how="left").merge(
        item_price_fallback, on="item_id", how="left"
    )
    base_df["sell_price_ref"] = (
        base_df["sell_price_ref"].fillna(base_df["_item_p_ref"]).fillna(global_p_med).astype(np.float64)
    )
    base_df["sell_price_train_min"] = (
        base_df["sell_price_train_min"]
        .fillna(base_df["_item_p_min"])
        .fillna(base_df["sell_price_ref"])
        .astype(np.float64)
    )
    base_df = base_df.drop(columns=["_item_p_ref", "_item_p_min"])

    sku_table = (
        base_df.groupby("item_id", observed=True, as_index=False)
        .agg(
            dept_id=("dept_id", "first"),
            cat_id=("cat_id", "first"),
            sku_velocity=("train_mean_demand", "mean"),
            sku_zero_rate=("zero_rate", "mean"),
            sku_price_ref=("sell_price_ref", "median"),
        )
        .sort_values("item_id", ignore_index=True)
    )
    sku_table["vel_pct_in_dept"] = (
        sku_table.groupby("dept_id", observed=True)["sku_velocity"]
        .rank(method="average", pct=True)
        .to_numpy(dtype=np.float64)
    )

    recent_sales = _slice_trailing_budget_window(sales_train, period_col, budget_window)[
        ["store_id", "item_id", period_col, var_col]
    ].copy()
    return base_df, sku_table, recent_sales


def generate_economic_scenario(
    sales_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    scenario: str = "retail_realistic",
    seed: int = 42,
    train_end_period: Any = None,
    cycle_time: int = 1,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float = 2,
    lead_time_keys: list[str] | None = None,
    budget_window: int = 56,
    budget_tightness_grid: tuple[float, ...] | list[float] = DEFAULT_BUDGET_TIGHTNESS_GRID,
    price_is_log1p: bool = False,
    homogeneous_fractile: float | None = None,
    period_col: str = "day",
    var_col: str = "demand",
    freq: str | TimeGranularity = "D",
    include_shelf_life: bool = False,
    holding_horizon: str = "review",
    _precomputed_inputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    *,
    train_end_day: Any = None,
) -> EconomicScenarioBundle:
    """
    Generate causally calibrated SKU-store unit economics and store working-capital budgets.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Historical demand panel containing at least ``('store_id', 'item_id', period_col, var_col)``
        and optional hierarchy columns ``('dept_id', 'cat_id', 'state_id')``.
    prices_df : pd.DataFrame
        Price panel containing ``('store_id', 'item_id', 'sell_price')`` (and optional ``period_col``).
    scenario : str, default "retail_realistic"
        Scenario name from :data:`ECONOMIC_SCENARIOS`.
    seed : int, default 42
        Random seed for reproducible SKU- and state-level draws.
    train_end_period : Any, optional
        Causal cutoff period: only demand and price observations with ``period_col <= train_end_period``
        are used to estimate SKU velocity, SBC regime, reference prices, and store budgets
        (supports integer period indices and timestamps; ``train_end_day`` is accepted as a
        backward-compatible keyword alias).
    cycle_time : int, default 1
        Replenishment review period ``R >= 1`` (in native panel periods) used to set
        ``salvage_value = max(0, c - h * R)``.
    lead_time : DiscreteDistribution | dict | int | float, default 2
        Replenishment lead-time specification (in native panel periods) used to calibrate causal
        store reference budgets.
    lead_time_keys : list[str], optional
        Columns mapping items to ``lead_time`` when ``lead_time`` is a dictionary.
    budget_window : int, default 56
        Number of trailing training periods used to calibrate ``reference_budget`` per store.
    budget_tightness_grid : sequence of float, default (inf, 0.95, 0.80, 0.65)
        Dimensionless budget multipliers ``beta`` applied to each store's causal ``reference_budget``.
    price_is_log1p : bool, default False
        Set ``True`` if ``prices_df['sell_price']`` was previously transformed with ``np.log1p``.
    homogeneous_fractile : float, optional
        Optional override for the target critical fractile when ``scenario='homogeneous_control'``.
    freq : str | TimeGranularity, default "D"
        Time granularity of the panel (e.g. ``"D"``, ``"h"``, ``"W"``, ``"MS"``, ``"step"``).
        Daily department holding-rate priors are automatically converted to per-period rates via
        ``1 / periods_per_day`` for non-daily calendar frequencies so ``unit_holding_cost`` is
        expressed per native panel period.

    Returns
    -------
    EconomicScenarioBundle
    """
    if scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {list(ECONOMIC_SCENARIOS)}.")
    if int(cycle_time) < 1:
        raise ValueError("'cycle_time' must be >= 1.")
    hh_mode = str(holding_horizon).strip().lower()
    if hh_mode not in ("review", "exposure"):
        raise ValueError(f"Unsupported holding_horizon={holding_horizon!r}. Choose from 'review' (h*R) or 'exposure' (h*(E[L]+R)).")

    gran = parse_time_granularity(freq)
    spec = SCENARIO_SPECS[scenario]
    rng = np.random.default_rng(int(seed))

    eff_cutoff = train_end_day if train_end_day is not None else train_end_period
    if _precomputed_inputs is not None:
        base_df, sku_table, recent_sales = (
            _precomputed_inputs[0].copy(),
            _precomputed_inputs[1].copy(),
            _precomputed_inputs[2],
        )
    else:
        base_df, sku_table, recent_sales = _prepare_causal_inputs(
            sales_df=sales_df,
            prices_df=prices_df,
            train_end_period=eff_cutoff,
            budget_window=budget_window,
            price_is_log1p=price_is_log1p,
            period_col=period_col,
            var_col=var_col,
            freq=gran,
        )

    n_unique_skus = len(sku_table)
    vel_pct = sku_table["vel_pct_in_dept"].to_numpy(dtype=np.float64)
    sku_zrate = sku_table["sku_zero_rate"].fillna(0.5).to_numpy(dtype=np.float64)

    if spec.homogeneous_fractile is not None or homogeneous_fractile is not None:
        target_alpha = float(homogeneous_fractile if homogeneous_fractile is not None else spec.homogeneous_fractile)
        if not (0.01 <= target_alpha <= 0.999):
            raise ValueError("'homogeneous_fractile' must lie in [0.01, 0.999].")
        sku_margin = np.full(n_unique_skus, 0.35, dtype=np.float64)
        sku_goodwill_rate = np.full(n_unique_skus, 0.10, dtype=np.float64)
        # Solve alpha_0 = (m_0 + g_0) / (m_0 + g_0 + r_h * (1 - m_0) * R) exactly for daily holding rate r_h:
        r_hold = ((0.35 + 0.10) * (1.0 - target_alpha)) / (target_alpha * (1.0 - 0.35) * float(cycle_time))
        sku_holding_rate = np.full(n_unique_skus, r_hold, dtype=np.float64)
    else:
        sku_margin = np.empty(n_unique_skus, dtype=np.float64)
        sku_holding_rate = np.empty(n_unique_skus, dtype=np.float64)
        sku_goodwill_rate = np.empty(n_unique_skus, dtype=np.float64)

        depts = sku_table["dept_id"].to_numpy()
        for d_name in np.unique(depts):
            mask = depts == d_name
            k = int(np.sum(mask))
            prior = DEFAULT_DEPARTMENT_PRIORS.get(str(d_name), DEFAULT_DEPARTMENT_PRIORS["DEFAULT"])

            u_beta = rng.beta(prior.margin_alpha, prior.margin_beta, size=k)
            base_m = prior.margin_low + (prior.margin_high - prior.margin_low) * u_beta
            # "Turns vs. Earns": fast movers (vel_pct -> 1) have tighter margins; slow movers have higher % margins
            tilt = spec.velocity_margin_tilt * (0.5 - vel_pct[mask])
            sku_margin[mask] = np.clip(base_m + spec.margin_shift + tilt, 0.12, 0.72)

            base_h = rng.uniform(prior.holding_daily_low, prior.holding_daily_high, size=k)
            # Slow/intermittent SKUs carry higher shelf-space & obsolescence cost per unit stocked
            interm_mult = 1.0 + (spec.intermittent_holding_boost - 1.0) * sku_zrate[mask]
            sku_holding_rate[mask] = base_h * spec.holding_multiplier * interm_mult

            base_g = rng.uniform(prior.goodwill_low, prior.goodwill_high, size=k)
            # High-velocity A-items carry stronger basket-abandonment penalty
            vel_g_mult = 1.0 + (spec.velocity_goodwill_boost - 1.0) * (vel_pct[mask] ** 1.5)
            sku_goodwill_rate[mask] = base_g * spec.goodwill_multiplier * vel_g_mult

        if spec.bimodal_contrast:
            # Split portfolio 50/50 into low-margin/high-holding staples vs. high-margin/high-goodwill flagships:
            is_flagship = rng.random(n_unique_skus) >= 0.50
            sku_margin = np.where(
                is_flagship,
                rng.uniform(0.48, 0.65, size=n_unique_skus),
                rng.uniform(0.15, 0.24, size=n_unique_skus),
            )
            sku_holding_rate = np.where(
                is_flagship,
                rng.uniform(0.022, 0.045, size=n_unique_skus),
                rng.uniform(0.065, 0.130, size=n_unique_skus),
            )
            sku_goodwill_rate = np.where(
                is_flagship,
                rng.uniform(0.22, 0.42, size=n_unique_skus),
                rng.uniform(0.00, 0.04, size=n_unique_skus),
            )

    sku_table["_sku_margin"] = sku_margin
    sku_table["_sku_holding_rate"] = sku_holding_rate
    sku_table["_sku_goodwill_rate"] = sku_goodwill_rate

    # Generate SKU-consistent synthetic shelf life & expiration disposal recovery using an
    # isolated sub-seeded RNG so non-perishable draws remain bit-for-bit identical:
    sl_rng = np.random.default_rng(int(seed) + 1_048_573)
    sku_sl_days = np.zeros(n_unique_skus, dtype=np.int64)
    sku_exp_salv_ratio = np.zeros(n_unique_skus, dtype=np.float64)
    if spec.homogeneous_fractile is not None or homogeneous_fractile is not None:
        h_sl_days = max(int(cycle_time) + 1, int(spec.homogeneous_shelf_life_days))
        sku_sl_days[:] = h_sl_days
        sku_exp_salv_ratio[:] = 0.10
    elif spec.bimodal_contrast:
        sl_flagship = sl_rng.random(n_unique_skus) >= 0.50
        # Non-flagship staples are short-life perishables (3-10d); flagships are 70% durable / 30% long-life (30-55d):
        flag_perish = sl_rng.random(n_unique_skus) < 0.30
        short_days = sl_rng.integers(3, 11, size=n_unique_skus, dtype=np.int64)
        long_days = np.where(flag_perish, sl_rng.integers(30, 56, size=n_unique_skus, dtype=np.int64), 0)
        sku_sl_days = np.where(sl_flagship, long_days, short_days).astype(np.int64)
        sku_exp_salv_ratio = np.where(
            sku_sl_days == 0,
            1.0 - 1e-6,
            np.where(
                sl_flagship,
                sl_rng.uniform(0.20, 0.40, size=n_unique_skus),
                sl_rng.uniform(0.00, 0.12, size=n_unique_skus),
            ),
        )
    else:
        depts_sl = sku_table["dept_id"].to_numpy()
        for d_name in np.unique(depts_sl):
            mask = depts_sl == d_name
            k = int(np.sum(mask))
            prior = DEFAULT_DEPARTMENT_PRIORS.get(str(d_name), DEFAULT_DEPARTMENT_PRIORS["DEFAULT"])
            p_prob = float(np.clip(prior.perishable_prob * spec.perishable_prob_multiplier, 0.0, 1.0))
            if p_prob <= 0.0 or prior.shelf_life_days_high <= 0:
                sku_sl_days[mask] = 0
                sku_exp_salv_ratio[mask] = 1.0 - 1e-6
            else:
                is_p = sl_rng.random(k) < p_prob
                lo_d = max(2, int(round(prior.shelf_life_days_low * spec.shelf_life_multiplier)))
                hi_d = max(lo_d, int(round(prior.shelf_life_days_high * spec.shelf_life_multiplier)))
                drawn_d = sl_rng.integers(lo_d, hi_d + 1, size=k, dtype=np.int64)
                # Fast-turning items tolerate the shortest shelf lives; very intermittent SKUs shift toward upper half:
                interm_shift = np.rint((hi_d - drawn_d) * 0.35 * sku_zrate[mask]).astype(np.int64)
                drawn_d = np.clip(drawn_d + interm_shift, lo_d, hi_d)
                sku_sl_days[mask] = np.where(is_p, drawn_d, 0)
                drawn_salv = sl_rng.uniform(prior.exp_salvage_low, max(prior.exp_salvage_low, prior.exp_salvage_high), size=k)
                sku_exp_salv_ratio[mask] = np.where(is_p, drawn_salv, 1.0 - 1e-6)

    ppd = gran.periods_per_day if (not gran.is_daily and not gran.is_step) else 1.0
    min_perish_periods = int(cycle_time) + 1
    sku_sl_periods = np.where(
        sku_sl_days > 0,
        np.maximum(min_perish_periods, np.rint(sku_sl_days.astype(np.float64) * ppd).astype(np.int64)),
        0,
    ).astype(np.int64)

    sku_table["_sku_sl_days"] = sku_sl_days
    sku_table["_sku_sl_periods"] = sku_sl_periods
    sku_table["_sku_exp_salv_ratio"] = sku_exp_salv_ratio

    # State-level logistics cost multiplier (keeps wholesale cost ~99% consistent across stores):
    unique_states = sorted(base_df["state_id"].astype(str).unique())
    if spec.state_cost_jitter_std > 0.0:
        state_mults = {
            st: float(np.clip(1.0 + rng.normal(0.0, spec.state_cost_jitter_std), 0.96, 1.04))
            for st in unique_states
        }
    else:
        state_mults = {st: 1.0 for st in unique_states}

    econ_df = base_df.merge(
        sku_table[
            [
                "item_id",
                "sku_price_ref",
                "_sku_margin",
                "_sku_holding_rate",
                "_sku_goodwill_rate",
                "_sku_sl_days",
                "_sku_sl_periods",
                "_sku_exp_salv_ratio",
            ]
        ],
        on="item_id",
        how="left",
    )

    p_ref = econ_df["sell_price_ref"].to_numpy(dtype=np.float64)
    p_min = econ_df["sell_price_train_min"].to_numpy(dtype=np.float64)
    st_mult = np.array([state_mults[str(s)] for s in econ_df["state_id"].to_numpy()], dtype=np.float64)

    if spec.homogeneous_fractile is not None or homogeneous_fractile is not None:
        # Exact constant margin ratio across every store-item reference price
        purch_cost = np.maximum(0.005, (1.0 - econ_df["_sku_margin"].to_numpy(dtype=np.float64)) * p_ref)
    else:
        # Anchor wholesale cost to SKU-wide reference price * state logistics factor, clamped below min promo price
        raw_cost = (1.0 - econ_df["_sku_margin"].to_numpy(dtype=np.float64)) * econ_df["sku_price_ref"].to_numpy(dtype=np.float64) * st_mult
        max_allowed_cost = 0.92 * np.minimum(p_ref, p_min)
        purch_cost = np.clip(np.round(raw_cost, 4), 0.005, np.maximum(0.006, max_allowed_cost))
        # Ensure strictly purch_cost < p_ref even for tiny sub-$0.25 items:
        purch_cost = np.minimum(purch_cost, 0.92 * p_ref)

    is_homogeneous = (spec.homogeneous_fractile is not None) or (homogeneous_fractile is not None)
    raw_h_rate = econ_df["_sku_holding_rate"].to_numpy(dtype=np.float64)
    if is_homogeneous:
        # Homogeneous control solved r_hold directly per native period so cycle holding matches target_alpha:
        min_p_rate = 1e-5 if (gran.is_daily or gran.is_step) else min(1e-5, 1e-5 / max(1.0, gran.periods_per_day))
        period_h_rate = np.clip(raw_h_rate, min_p_rate, 0.95 / float(cycle_time))
        daily_h_rate = period_h_rate * (gran.periods_per_day if not gran.is_step else 1.0)
    else:
        # Department priors specify daily holding rates; rescale to per-period rates for non-daily frequencies:
        rate_scale = (1.0 / gran.periods_per_day) if (not gran.is_daily and not gran.is_step) else 1.0
        min_p_rate = 1e-5 * min(1.0, rate_scale)
        period_h_rate = np.clip(raw_h_rate * rate_scale, min_p_rate, 0.95 / float(cycle_time))
        daily_h_rate = period_h_rate / rate_scale

    unit_hold_cost = purch_cost * period_h_rate
    cycle_hold_cost = unit_hold_cost * float(cycle_time)
    exp_lt_vec = _resolve_expected_lead_times(econ_df, lead_time=lead_time, lead_time_keys=lead_time_keys)
    exposure_periods_vec = np.maximum(float(cycle_time), exp_lt_vec + float(cycle_time))
    exposure_hold_cost = unit_hold_cost * exposure_periods_vec
    eff_hold_cost = exposure_hold_cost if hh_mode == "exposure" else cycle_hold_cost
    if hh_mode == "exposure":
        # Do not clamp effective carry-over salvage at 0 when h * (E[L] + R) > c, so C_o = c - v == h * (E[L] + R) holds exactly:
        carryover_salvage_val = np.minimum(purch_cost - eff_hold_cost, purch_cost * (1.0 - 1e-6))
    else:
        carryover_salvage_val = np.maximum(0.0, purch_cost - cycle_hold_cost)
        carryover_salvage_val = np.minimum(carryover_salvage_val, purch_cost * (1.0 - 1e-6))

    sl_days_col = econ_df["_sku_sl_days"].to_numpy(dtype=np.int64)
    sl_periods_col = econ_df["_sku_sl_periods"].to_numpy(dtype=np.int64)
    is_perish_col = sl_periods_col > 0
    exp_salv_ratio_col = econ_df["_sku_exp_salv_ratio"].to_numpy(dtype=np.float64)
    exp_salvage_val = np.where(
        is_perish_col,
        np.clip(purch_cost * exp_salv_ratio_col, 0.0, purch_cost * 0.90),
        purch_cost * (1.0 - 1e-6),
    )

    if include_shelf_life:
        # Shelf-life-aware mode: perishable items use disposal recovery salvage_value (so pc - sv is
        # expiration write-off cost c_exp), while non-perishable items set pc - sv ~ 0 so passing
        # holding_cost = cycle_holding_cost applies h_i * R uniformly without double-counting:
        salvage_val = exp_salvage_val.copy()
    else:
        salvage_val = carryover_salvage_val

    goodwill_rate = econ_df["_sku_goodwill_rate"].to_numpy(dtype=np.float64)
    shortage_pen = goodwill_rate * p_ref

    cu_ref = (p_ref - purch_cost) + shortage_pen
    co_ref = eff_hold_cost if include_shelf_life else (purch_cost - salvage_val)
    crit_fractile = np.clip(cu_ref / np.maximum(1e-12, cu_ref + co_ref), 0.0, 1.0)

    econ_df["gross_margin_ref"] = (p_ref - purch_cost) / p_ref
    econ_df["purchase_cost"] = purch_cost
    econ_df["period_holding_rate"] = period_h_rate
    econ_df["daily_holding_rate"] = daily_h_rate
    econ_df["unit_holding_cost"] = unit_hold_cost
    econ_df["cycle_holding_cost"] = cycle_hold_cost
    econ_df["exposure_periods_mean"] = exposure_periods_vec
    econ_df["exposure_holding_cost"] = exposure_hold_cost
    econ_df["is_perishable"] = is_perish_col
    econ_df["shelf_life_days"] = sl_days_col
    econ_df["shelf_life_periods"] = sl_periods_col
    econ_df["expiration_salvage_value"] = exp_salvage_val
    econ_df["salvage_value"] = salvage_val
    econ_df["goodwill_penalty_rate"] = goodwill_rate
    econ_df["shortage_penalty"] = shortage_pen
    econ_df["underage_cost_ref"] = cu_ref
    econ_df["overage_cost_ref"] = co_ref
    econ_df["unconstrained_crit_fractile"] = crit_fractile
    econ_df["economic_scenario"] = scenario
    econ_df["econ_seed"] = int(seed)
    econ_df["cycle_time"] = int(cycle_time)

    econ_df = econ_df.drop(
        columns=[
            "sku_price_ref",
            "_sku_margin",
            "_sku_holding_rate",
            "_sku_goodwill_rate",
            "_sku_sl_days",
            "_sku_sl_periods",
            "_sku_exp_salv_ratio",
        ]
    )
    validate_economic_dataframe(econ_df)

    # 4. Calibrate causal, model-independent store reference budgets across tightness levels:
    budgets_df = _compute_causal_reference_budgets(
        sales_train_df=recent_sales,
        sku_econ_df=econ_df,
        lead_time=lead_time,
        lead_time_keys=lead_time_keys,
        cycle_time=int(cycle_time),
        budget_window=int(budget_window),
        budget_tightness_grid=budget_tightness_grid,
        period_col=period_col,
        var_col=var_col,
    )
    summary_df = summarize_economic_scenario(econ_df)

    logger.info(
        "Generated economic scenario '%s' (seed=%d, skus=%d, stores=%d): "
        "margin_mean=%.1f%%, crit_fractile [p05=%.3f, med=%.3f, p95=%.3f]",
        scenario,
        seed,
        len(econ_df),
        econ_df["store_id"].nunique(),
        100.0 * float(econ_df["gross_margin_ref"].mean()),
        float(np.quantile(crit_fractile, 0.05)),
        float(np.median(crit_fractile)),
        float(np.quantile(crit_fractile, 0.95)),
    )
    return EconomicScenarioBundle(
        scenario=scenario,
        seed=int(seed),
        cycle_time=int(cycle_time),
        sku_economics_df=econ_df,
        store_budgets_df=budgets_df,
        summary_df=summary_df,
        freq=gran.freq,
        include_shelf_life=bool(include_shelf_life),
        holding_horizon=hh_mode,
    )


def attach_dynamic_economics(
    df: pd.DataFrame,
    econ_df: pd.DataFrame,
    prices_df: pd.DataFrame | None = None,
    cycle_time: int = 1,
    price_is_log1p: bool = False,
    period_col: str = "day",
    include_shelf_life: bool = False,
    holding_horizon: str = "review",
) -> pd.DataFrame:
    """
    Join SKU-store unit economics and dynamic ``sell_price`` onto forecast / simulation rows.

    How dynamic pricing is handled
    ------------------------------
    1. If ``prices_df`` is provided (with ``('store_id', 'item_id', period_col, 'sell_price')``),
       joins the exact period-level dynamic ``sell_price`` onto ``df``. Otherwise uses existing
       ``df['sell_price']`` (converting via ``np.expm1`` when ``price_is_log1p=True``).
    2. Missing or zero pre-launch prices fall back cleanly to the SKU-store causal ``sell_price_ref``.
    3. Recomputes ``salvage_value = max(0, purchase_cost - unit_holding_cost * cycle_time)`` for the
       requested ``cycle_time`` and records each row's per-period ``dynamic_crit_fractile``.
    """
    if int(cycle_time) < 1:
        raise ValueError("'cycle_time' must be >= 1.")
    hh_mode = str(holding_horizon).strip().lower()
    if hh_mode not in ("review", "exposure"):
        raise ValueError(f"Unsupported holding_horizon={holding_horizon!r}. Choose from 'review' or 'exposure'.")

    out = df.copy()
    econ_cols = [
        c
        for c in (
            "store_id",
            "item_id",
            "sell_price_ref",
            "purchase_cost",
            "period_holding_rate",
            "daily_holding_rate",
            "unit_holding_cost",
            "cycle_holding_cost",
            "exposure_periods_mean",
            "exposure_holding_cost",
            "is_perishable",
            "shelf_life_days",
            "shelf_life_periods",
            "expiration_salvage_value",
            "salvage_value",
            "shortage_penalty",
            "unconstrained_crit_fractile",
            "economic_scenario",
            "econ_seed",
        )
        if c in econ_df.columns
    ]
    drop_existing = [c for c in econ_cols if c not in ("store_id", "item_id") and c in out.columns]
    if drop_existing:
        out = out.drop(columns=drop_existing)

    out = out.merge(econ_df[econ_cols], on=["store_id", "item_id"], how="left")

    # Resolve dynamic sell_price per (store_id, item_id, day):
    if prices_df is not None:
        p_sub = prices_df[["store_id", "item_id", period_col, "sell_price"]].copy()
        if price_is_log1p:
            p_sub["sell_price"] = np.expm1(p_sub["sell_price"].to_numpy(dtype=np.float64))
        p_sub = p_sub.rename(columns={"sell_price": "_dyn_sell_price"})
        out = out.merge(p_sub, on=["store_id", "item_id", period_col], how="left")
        if "sell_price" in out.columns:
            existing_p = (
                np.expm1(out["sell_price"].to_numpy(dtype=np.float64))
                if price_is_log1p
                else out["sell_price"].to_numpy(dtype=np.float64)
            )
            dyn_p = out["_dyn_sell_price"].to_numpy(dtype=np.float64)
            out["sell_price"] = np.where(np.isfinite(dyn_p) & (dyn_p > 0.0), dyn_p, existing_p)
        else:
            out["sell_price"] = out["_dyn_sell_price"]
        out = out.drop(columns=["_dyn_sell_price"])
    elif "sell_price" in out.columns:
        if price_is_log1p:
            out["sell_price"] = np.expm1(out["sell_price"].to_numpy(dtype=np.float64))
    else:
        out["sell_price"] = out["sell_price_ref"]

    # Fallback any missing / <= 0 sell_price to sell_price_ref:
    p_arr = out["sell_price"].to_numpy(dtype=np.float64)
    p_ref = out["sell_price_ref"].to_numpy(dtype=np.float64)
    p_arr = np.where(np.isfinite(p_arr) & (p_arr > 0.0), p_arr, p_ref)
    out["sell_price"] = p_arr

    c_arr = out["purchase_cost"].to_numpy(dtype=np.float64)
    h_arr = out["unit_holding_cost"].to_numpy(dtype=np.float64)
    b_arr = out["shortage_penalty"].to_numpy(dtype=np.float64)
    cyc_h = h_arr * float(cycle_time)
    out["cycle_holding_cost"] = cyc_h
    if hh_mode == "exposure":
        if "exposure_periods_mean" in out.columns:
            exp_p = out["exposure_periods_mean"].to_numpy(dtype=np.float64)
            eff_h = h_arr * np.maximum(float(cycle_time), exp_p)
        elif "exposure_holding_cost" in out.columns:
            eff_h = out["exposure_holding_cost"].to_numpy(dtype=np.float64)
        else:
            eff_h = cyc_h
        out["exposure_holding_cost"] = eff_h
    else:
        eff_h = cyc_h

    if include_shelf_life and "expiration_salvage_value" in out.columns:
        v_arr = np.minimum(out["expiration_salvage_value"].to_numpy(dtype=np.float64), c_arr * (1.0 - 1e-6))
        co_dyn = eff_h
    elif hh_mode == "exposure":
        v_arr = np.minimum(c_arr - eff_h, c_arr * (1.0 - 1e-6))
        co_dyn = c_arr - v_arr
    else:
        # Recompute cycle-adjusted carry-over salvage_value = max(0, c - h * R) < c:
        v_arr = np.maximum(0.0, c_arr - cyc_h)
        v_arr = np.minimum(v_arr, c_arr * (1.0 - 1e-6))
        co_dyn = c_arr - v_arr
    out["salvage_value"] = v_arr

    # Guard against extreme unseen clearance markdowns where p_t - c + b <= 0:
    num = p_arr - c_arr + b_arr
    denom = num + co_dyn
    dyn_cf = np.where(
        (num <= 0.0) | (denom <= 0.0),
        0.0,
        np.clip(num / np.maximum(1e-12, denom), 0.0, 1.0),
    )
    out["dynamic_crit_fractile"] = dyn_cf
    return out


def generate_economic_scenario_suite(
    sales_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    scenarios: tuple[str, ...] | list[str] = ECONOMIC_SCENARIOS,
    seeds: tuple[int, ...] | list[int] = (42, 43, 44),
    train_end_period: Any = None,
    cycle_time: int = 1,
    lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution] | int | float = 2,
    lead_time_keys: list[str] | None = None,
    budget_window: int = 56,
    budget_tightness_grid: tuple[float, ...] | list[float] = DEFAULT_BUDGET_TIGHTNESS_GRID,
    price_is_log1p: bool = False,
    period_col: str = "day",
    var_col: str = "demand",
    freq: str | TimeGranularity = "D",
    include_shelf_life: bool = False,
    holding_horizon: str = "review",
    *,
    train_end_day: Any = None,
) -> dict[tuple[str, int], EconomicScenarioBundle]:
    """
    Generate the full multi-scenario x multi-seed synthetic economic benchmark suite.
    Precomputes causal training statistics once across all ``(scenario, seed)`` combinations.
    """
    eff_cutoff = train_end_day if train_end_day is not None else train_end_period
    gran = parse_time_granularity(freq)
    precomputed = _prepare_causal_inputs(
        sales_df=sales_df,
        prices_df=prices_df,
        train_end_period=eff_cutoff,
        budget_window=budget_window,
        price_is_log1p=price_is_log1p,
        period_col=period_col,
        var_col=var_col,
        freq=gran,
    )
    bundles: dict[tuple[str, int], EconomicScenarioBundle] = {}
    for scen in scenarios:
        for sd in seeds:
            bundles[(str(scen), int(sd))] = generate_economic_scenario(
                sales_df=sales_df,
                prices_df=prices_df,
                scenario=str(scen),
                seed=int(sd),
                train_end_period=eff_cutoff,
                cycle_time=cycle_time,
                lead_time=lead_time,
                lead_time_keys=lead_time_keys,
                budget_window=budget_window,
                budget_tightness_grid=budget_tightness_grid,
                price_is_log1p=price_is_log1p,
                period_col=period_col,
                var_col=var_col,
                freq=gran,
                include_shelf_life=include_shelf_life,
                holding_horizon=holding_horizon,
                _precomputed_inputs=precomputed,
            )
    return bundles
