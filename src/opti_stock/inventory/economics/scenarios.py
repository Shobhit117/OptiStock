"""Economic scenario specifications, department priors, and `EconomicScenarioBundle`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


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
        from opti_stock.inventory.economics.generator import attach_dynamic_economics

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
