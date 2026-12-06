"""
Tests for composable `ReplenishmentPolicy` strategies, integer vs. continuous float
simulation (`quantity_dtype="int" | "float" | "auto"`), replenishment lot-sizing / `(R, s, S)`
physics (`min_order_qty`, `order_multiple`, `reorder_point`), and Pandas 4.0 warning cleanliness.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling.distributions.quantile import ContinuousQuantileDistribution
from probabilistic_modeling.distributions.discrete import DiscreteDistribution
from probabilistic_modeling.features import CalendarDimension, CalendarFeatureBlock, GregorianCalendar, HinduCalendar
from probabilistic_modeling.inventory import (
    AutoPolicy,
    ForecastKingsPolicy,
    InventorySimulator,
    KingsPolicy,
    NewsvendorPolicy,
    PolicyContext,
    PrecomputedPolicy,
    QuantilePolicy,
    ReplenishmentPolicy,
    resolve_target_inventory,
    simulate_inventory,
    solve_multi_product_newsvendor,
    solve_multi_product_newsvendor_kings,
)
from probabilistic_modeling.time_series import DiscreteTimeSeries


def _make_panel_and_history(seed: int = 42, fractional: bool = False):
    rng = np.random.default_rng(seed)
    items = ["sku_a", "sku_b"]
    hist_rows = []
    for idx, sku in enumerate(items):
        lam = 4.0 + 3.0 * idx
        for d in range(1, 41):
            val = rng.gamma(shape=3.0, scale=lam / 3.0) if fractional else float(rng.poisson(lam))
            hist_rows.append({"store_id": "S1", "item_id": sku, "day": d, "demand": val})
    history = pd.DataFrame(hist_rows)

    q_grid = np.array([0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64)
    eval_rows = []
    for idx, sku in enumerate(items):
        mu = 4.2 + 3.1 * idx
        price = 12.0 + 4.0 * idx
        cost = 5.0 + 2.0 * idx
        for d in range(41, 56):
            dem = float(rng.gamma(shape=3.0, scale=mu / 3.0)) if fractional else int(rng.poisson(mu))
            if fractional:
                q_vals = np.quantile(rng.gamma(shape=6.0, scale=(2.0 * mu) / 6.0, size=2000), q_grid)
                dist = ContinuousQuantileDistribution(q_grid, q_vals)
            else:
                support = np.arange(0, 35, dtype=np.int64)
                pmf = np.exp(-2.0 * mu) * np.power(2.0 * mu, support) / np.array(
                    [float(math.factorial(int(k))) if k <= 20 else 1e30 for k in support]
                )
                pmf = pmf / pmf.sum()
                dist = DiscreteDistribution(pmf, 0)
            eval_rows.append(
                {
                    "store_id": "S1",
                    "item_id": sku,
                    "day": d,
                    "target_t_plus_0": dem,
                    "target_t_plus_0_mu": mu,
                    "target_t_plus_1_mu": mu * 1.05,
                    "target_t_plus_2_mu": mu * 0.98,
                    "demand_distribution": dist,
                    "sell_price": price,
                    "purchase_cost": cost,
                    "shortage_penalty": 2.5,
                    "salvage_value": 1.0,
                    "unit_holding_cost": 0.15,
                }
            )
    eval_df = pd.DataFrame(eval_rows)
    full_history = pd.concat(
        [
            history,
            eval_df[["store_id", "item_id", "day", "target_t_plus_0"]].rename(columns={"target_t_plus_0": "demand"}),
        ],
        ignore_index=True,
    )
    lt = DiscreteDistribution(np.array([0.6, 0.4], dtype=np.float64), 1)
    return full_history, eval_df, lt


def test_composable_policy_classes_match_legacy_strings_bit_for_bit():
    history, eval_df, lt = _make_panel_and_history(seed=7, fractional=False)
    common = dict(
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        demand_col="target_t_plus_0",
        lead_time=lt,
        cycle_time=1,
        history=history,
        group_cols=["store_id"],
        random_seed=123,
    )

    pairs = [
        (
            QuantilePolicy(service_level=0.90, rounding="ceil"),
            dict(policy="quantile", service_level=0.90, quantile_rounding="ceil"),
        ),
        (
            KingsPolicy(service_level=0.90, window=28, method="trailing", rounding="round"),
            dict(
                policy="kings",
                service_level=0.90,
                kings_window=28,
                kings_method="trailing",
                kings_rounding="round",
            ),
        ),
        (
            ForecastKingsPolicy(service_level=0.90, window=28, method="trailing", rounding="ceil"),
            dict(
                policy="forecast_kings",
                service_level=0.90,
                kings_window=28,
                kings_method="trailing",
                kings_rounding="ceil",
            ),
        ),
        (
            NewsvendorPolicy(budget=65.0, solver="exact", rounding="ceil"),
            dict(policy="newsvendor", budget=65.0, quantile_rounding="ceil"),
        ),
        (
            NewsvendorPolicy(budget=65.0, solver="kings", window=28, rounding="round"),
            dict(policy="newsvendor_kings", budget=65.0, kings_window=28, kings_rounding="round"),
        ),
        (
            NewsvendorPolicy(budget=65.0, solver="forecast_kings", window=28, rounding="round"),
            dict(policy="newsvendor_forecast_kings", budget=65.0, kings_window=28, kings_rounding="round"),
        ),
    ]

    for policy_obj, legacy_kwargs in pairs:
        res_obj = simulate_inventory(eval_df, policy=policy_obj, **common)
        res_str = simulate_inventory(eval_df, **legacy_kwargs, **common)
        pd.testing.assert_frame_equal(res_obj.trajectory_df, res_str.trajectory_df)
        pd.testing.assert_frame_equal(res_obj.summary_df, res_str.summary_df)

    # Verify PrecomputedPolicy and AutoPolicy as well:
    pre_df = resolve_target_inventory(eval_df, policy=QuantilePolicy(service_level=0.95))
    res_pre = simulate_inventory(pre_df, policy=PrecomputedPolicy(), **common)
    res_auto = simulate_inventory(pre_df, policy=AutoPolicy(), **common)
    pd.testing.assert_frame_equal(res_pre.trajectory_df, res_auto.trajectory_df)


def test_custom_user_replenishment_policy_subclass():
    class ConstantDaysOfSupplyPolicy(ReplenishmentPolicy):
        policy_name = "constant_dos"

        def __init__(self, periods_of_supply: float):
            self.periods_of_supply = float(periods_of_supply)

        def resolve(self, df: pd.DataFrame, context: PolicyContext) -> pd.DataFrame:
            out = df.copy()
            raw = self.periods_of_supply * out["target_t_plus_0_mu"].to_numpy(dtype=np.float64)
            out[context.target_col] = raw if context.quantity_dtype == "float" else np.ceil(raw).astype(np.int64)
            return out

    _, eval_df, lt = _make_panel_and_history(seed=11, fractional=True)
    sim = InventorySimulator(
        lead_time=lt,
        cycle_time=1,
        policy=ConstantDaysOfSupplyPolicy(periods_of_supply=2.5),
        quantity_dtype="float",
        random_seed=99,
    )
    res = sim.run(eval_df, ts_id_cols=["store_id", "item_id"], period_col="day")
    assert res.quantity_dtype == "float"
    assert np.issubdtype(res.trajectory_df["target_inventory"].dtype, np.floating)
    expected_first = 2.5 * eval_df.sort_values(["store_id", "item_id", "day"])["target_t_plus_0_mu"].iloc[0]
    assert np.isclose(res.trajectory_df["target_inventory"].iloc[0], expected_first)


def test_continuous_float_simulation_and_tight_newsvendor_budget():
    history, eval_df, lt = _make_panel_and_history(seed=21, fractional=True)

    # 1) Continuous Newsvendor solver hits tight budget without integer jump slack:
    day0 = eval_df[eval_df["day"] == 41].reset_index(drop=True)
    budget = 60.0
    q_cont = solve_multi_product_newsvendor(
        day0["demand_distribution"].tolist(),
        day0["sell_price"].to_numpy(),
        day0["purchase_cost"].to_numpy(),
        day0["shortage_penalty"].to_numpy(),
        available_budget=budget,
        salvage_value=day0["salvage_value"].to_numpy(),
        quantile_rounding="none",
    )
    assert q_cont.dtype == np.float64
    spend_cont = float(np.sum(q_cont * day0["purchase_cost"].to_numpy()))
    assert spend_cont <= budget + 1e-5
    assert spend_cont > budget - 0.25  # tight continuous binding budget

    # Continuous King's Newsvendor also returns smooth float64 quantities hitting budget tightly:
    q_kings_cont = solve_multi_product_newsvendor_kings(
        np.array([10.5, 18.2]),
        np.array([3.1, 4.7]),
        day0["sell_price"].to_numpy(),
        day0["purchase_cost"].to_numpy(),
        day0["shortage_penalty"].to_numpy(),
        available_budget=budget,
        salvage_value=day0["salvage_value"].to_numpy(),
        rounding="none",
        tol=1e-6,
    )
    assert q_kings_cont.dtype == np.float64
    assert np.isclose(np.sum(q_kings_cont * day0["purchase_cost"].to_numpy()), budget, atol=1e-4)

    # 2) Full float simulation + Monte Carlo replications + mass balance & P&L checks:
    res_float = simulate_inventory(
        eval_df,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        demand_col="target_t_plus_0",
        lead_time=lt,
        cycle_time=1,
        policy=ForecastKingsPolicy(service_level=0.92, window=28),
        history=history,
        quantity_dtype="float",
        n_mc_simulations=15,
        random_seed=55,
    )
    traj = res_float.trajectory_df
    assert res_float.quantity_dtype == "float"
    for col in ("demand", "target_inventory", "sold", "lost_sales", "closing_inv", "order_placed"):
        assert traj[col].dtype == np.float64
    # Verify non-integral quantities flow through without truncation:
    assert not np.all(np.isclose(traj["demand"], np.round(traj["demand"])))
    assert not np.all(np.isclose(traj["target_inventory"], np.round(traj["target_inventory"])))
    # Physical conservation on every item-period (no backlog):
    np.testing.assert_allclose(traj["sold"] + traj["lost_sales"], traj["demand"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        traj["on_hand_before_demand"] - traj["sold"],
        traj["closing_inv"],
        rtol=1e-12,
        atol=1e-12,
    )
    assert res_float.mc_summary_df is not None
    assert set(res_float.mc_summary_df["metric"]) >= {
        "fill_rate",
        "cycle_service_level",
        "stockout_frequency",
        "avg_closing_inv",
        "total_ordered",
    }

    # 3) quantity_dtype="auto" detects fractional demand automatically:
    res_auto_float = simulate_inventory(
        eval_df,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        demand_col="target_t_plus_0",
        lead_time=lt,
        cycle_time=1,
        policy=QuantilePolicy(service_level=0.90),
        quantity_dtype="auto",
        random_seed=55,
    )
    assert res_auto_float.quantity_dtype == "float"
    assert res_auto_float.trajectory_df["sold"].dtype == np.float64

    _, int_eval_df, _ = _make_panel_and_history(seed=21, fractional=False)
    int_eval_as_float_col = int_eval_df.copy()
    int_eval_as_float_col["target_t_plus_0"] = int_eval_as_float_col["target_t_plus_0"].astype(np.float64)
    res_auto_int = simulate_inventory(
        int_eval_as_float_col,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        demand_col="target_t_plus_0",
        lead_time=lt,
        cycle_time=1,
        policy=QuantilePolicy(service_level=0.90),
        quantity_dtype="auto",
        random_seed=55,
    )
    assert res_auto_int.quantity_dtype == "int"
    assert res_auto_int.trajectory_df["sold"].dtype == np.int64


def test_replenishment_physics_moq_order_multiple_and_reorder_point():
    # Deterministic 1-SKU trace to verify exact MOQ, lot-multiple, and (R, s, S) mechanics:
    df_int = pd.DataFrame(
        {
            "item_id": ["sku_1"] * 6,
            "day": [1, 2, 3, 4, 5, 6],
            "target_t_plus_0": [2, 1, 2, 8, 1, 2],
            "target_inventory": [10, 10, 10, 10, 10, 10],
            "rop": [5, 5, 5, 5, 5, 5],
        }
    )
    res_rss = simulate_inventory(
        df_int,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=1,
        policy=PrecomputedPolicy(),
        initial_inventory=10,
        reorder_point="rop",
        min_order_qty=6,
        order_multiple=4,
        quantity_dtype="int",
    )
    orders = res_rss.trajectory_df["order_placed"].tolist()
    # Review occurs at start of each period before demand:
    # Day 1: inv_pos=10 (>5) -> 0; close=8
    # Day 2: inv_pos=8  (>5) -> 0; close=7
    # Day 3: inv_pos=7  (>5) -> 0; close=5
    # Day 4: inv_pos=5 (<=5) -> raw deficit 10 - 5 = 5 -> bumped to MOQ=6 -> rounded up to multiple of 4 => 8!
    assert orders[:4] == [0, 0, 0, 8]
    for q in orders:
        assert q == 0 or (q >= 6 and q % 4 == 0)

    # Also verify fractional lot-size increments (e.g. 0.5 kg packs) in float mode:
    df_flt = pd.DataFrame(
        {
            "item_id": ["bulk_1"] * 4,
            "day": [1, 2, 3, 4],
            "target_t_plus_0": [1.2, 0.7, 2.1, 0.4],
            "target_inventory": [5.0, 5.0, 5.0, 5.0],
        }
    )
    res_flt = simulate_inventory(
        df_flt,
        ts_id_cols=["item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=1,
        policy=PrecomputedPolicy(),
        initial_inventory=5.0,
        min_order_qty=1.5,
        order_multiple=0.5,
        quantity_dtype="float",
    )
    flt_orders = res_flt.trajectory_df["order_placed"].to_numpy()
    # Day 1: inv_pos=5.0 -> 0.0; close=3.8
    # Day 2: inv_pos=3.8 -> raw deficit 1.2 -> bumped to MOQ 1.5 (already multiple of 0.5) => 1.5
    assert np.allclose(flt_orders[:2], [0.0, 1.5])
    for q in flt_orders:
        assert q == 0.0 or (q >= 1.5 - 1e-9 and np.isclose(np.remainder(q, 0.5), 0.0, atol=1e-9))


def test_zero_pandas4_warnings_across_calendars_timeseries_and_simulation():
    p4_cls = getattr(pd.errors, "Pandas4Warning", None)
    with warnings.catch_warnings():
        if p4_cls is not None:
            warnings.simplefilter("error", p4_cls)

        dates = pd.date_range("2024-01-01", periods=45, freq="D")
        dim = CalendarDimension([GregorianCalendar(), HinduCalendar(festival_names=["diwali"])])
        rows = []
        for sku, lam in [("a", 3), ("b", 1)]:
            rows.append(
                pd.DataFrame(
                    {
                        "store_id": "S1",
                        "item_id": sku,
                        "date": dates,
                        "day": np.arange(1, len(dates) + 1),
                        "demand": np.arange(len(dates)) % (lam + 2),
                    }
                )
            )
        sales = pd.concat(rows, ignore_index=True)
        cal = pd.DataFrame({"day": np.arange(1, len(dates) + 5), "date": pd.date_range("2024-01-01", periods=len(dates) + 4)})

        ts = DiscreteTimeSeries(
            sales,
            ["store_id", "item_id"],
            "day",
            "demand",
            lags=(1, 7),
            rolling_windows=(7,),
            num_future_targets=2,
            num_test_periods=5,
            fit_historical_distributions=True,
        )
        ts.add_calendar_features(
            cal[["day", "date"]],
            day_of_week_col=None,
            use_week_end_feature=True,
            use_day_of_week_features=False,
        )
        ts.add_feature_block(CalendarFeatureBlock(dim, columns=["day_of_week", "doy_sin_1"]), calendar_df=cal)

        history, eval_df, lt = _make_panel_and_history(seed=3, fractional=False)
        res = simulate_inventory(
            eval_df,
            ts_id_cols=["store_id", "item_id"],
            period_col="day",
            demand_col="target_t_plus_0",
            lead_time=lt,
            cycle_time=1,
            policy=QuantilePolicy(service_level=0.95),
            history=history,
            random_seed=7,
        )
        assert len(res.summary_df) == 1
