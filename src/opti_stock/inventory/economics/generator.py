"""Synthetic retail unit economics generation (`generate_economic_scenario`, `attach_dynamic_economics`)."""
from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.inventory.economics.budgets import (
    _compute_causal_reference_budgets,
    _filter_up_to_period,
    _resolve_expected_lead_times,
    _slice_trailing_budget_window,
    summarize_economic_scenario,
    validate_economic_dataframe,
)
from opti_stock.time_granularity import parse_time_granularity
from opti_stock.time_series import classify_demand_regimes
from opti_stock.inventory.economics.scenarios import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    DEFAULT_DEPARTMENT_PRIORS,
    DepartmentEconPrior,
    ECONOMIC_SCENARIOS,
    EconomicScenarioBundle,
    EconomicScenarioSpec,
    SCENARIO_SPECS,
    UNCONSTRAINED_BUDGET_SENTINEL,
)

logger = logging.getLogger(__name__)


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
