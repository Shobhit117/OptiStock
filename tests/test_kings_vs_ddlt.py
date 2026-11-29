import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    DiscreteDistribution,
    InventorySimulator,
    compute_forecast_kings_target_inventory,
    compute_kings_target_inventory,
    resolve_target_inventory,
    simulate_inventory,
)


def test_compute_kings_target_inventory_and_simulation():
    # Build synthetic 2-SKU history over 30 training days + 5 test decision days
    rows = []
    rng = np.random.default_rng(123)
    for item_id, rate in [("ITEM_A", 2.0), ("ITEM_B", 6.0)]:
        demands = rng.poisson(rate, size=35)
        for d_idx, dem in enumerate(demands, start=1):
            rows.append({"store_id": "CA_1", "item_id": item_id, "day": d_idx, "demand": int(dem)})
    history_df = pd.DataFrame(rows)

    test_df = history_df[history_df["day"] > 30].rename(columns={"demand": "target_t_plus_0"}).copy()
    lt_dist = DiscreteDistribution(np.array([0.2, 0.5, 0.3]), 1, 1)

    # 1. Test compute_kings_target_inventory directly
    kings_80 = compute_kings_target_inventory(
        test_df,
        lead_time=lt_dist,
        cycle_time=1,
        service_level=0.80,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        window=28,
        method="trailing",
        rounding="round",
    )
    kings_99 = compute_kings_target_inventory(
        test_df,
        lead_time=lt_dist,
        cycle_time=1,
        service_level=0.99,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        window=28,
        method="trailing",
        rounding="ceil",
    )
    assert "target_inventory" in kings_80.columns
    assert "kings_safety_stock" in kings_80.columns
    assert np.all(kings_99["target_inventory"].to_numpy() >= kings_80["target_inventory"].to_numpy())

    # 2. Test simulate_inventory with policy='kings'
    sim_king = simulate_inventory(
        test_df,
        lead_time=lt_dist,
        cycle_time=1,
        policy="kings",
        service_level=0.95,
        history=history_df,
        kings_window=28,
        kings_method="trailing",
        kings_rounding="round",
    )
    assert "avg_target_inventory" in sim_king.summary_df.columns
    assert float(sim_king.summary_df["fill_rate"].iloc[0]) > 0.0

    # 3. Test quantile_rounding='round' vs 'ceil' on discrete distributions
    ddlt_df = test_df.copy()
    ddlt_df["demand_distribution"] = [
        DiscreteDistribution.from_parametric("poisson", (6.0, 0)) for _ in range(len(ddlt_df))
    ]
    res_ceil = resolve_target_inventory(ddlt_df, policy="quantile", service_level=0.85, quantile_rounding="ceil")
    res_round = resolve_target_inventory(ddlt_df, policy="quantile", service_level=0.85, quantile_rounding="round")
    assert np.all(res_ceil["target_inventory"].to_numpy() >= res_round["target_inventory"].to_numpy())


def test_forecast_kings_cycle_stock_integer_and_fractional_exposure():
    rows = []
    rng = np.random.default_rng(7)
    for item_id, cat_id, rate in [("ITEM_A", "FOODS", 3.0), ("ITEM_B", "HOBBIES", 1.5)]:
        demands = rng.poisson(rate, size=40)
        for d_idx, dem in enumerate(demands, start=1):
            rows.append(
                {
                    "store_id": "CA_1",
                    "cat_id": cat_id,
                    "item_id": item_id,
                    "day": d_idx,
                    "demand": int(dem),
                }
            )
    history_df = pd.DataFrame(rows)
    pred_df = history_df[history_df["day"] > 35].rename(columns={"demand": "target_t_plus_0"}).copy()

    # Add 12 horizons out of lexicographical order (including 10, 11) to test numeric horizon sorting
    for h in [10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
        pred_df[f"target_t_plus_{h}_mu"] = float(h + 1)

    # Heterogeneous lead times:
    # FOODS: E[L] = 2.0 -> M = E[L] + 1 = 3.0 -> h=0,1,2 -> 1 + 2 + 3 = 6.0
    # HOBBIES: E[L] = 0.2*1 + 0.5*2 + 0.3*3 = 2.1 -> M = 3.1 -> (1 + 2 + 3) + 0.1 * 4 = 6.4
    lt_map = {
        ("CA_1", "FOODS"): DiscreteDistribution(np.array([1.0]), 2, 1),
        ("CA_1", "HOBBIES"): DiscreteDistribution(np.array([0.2, 0.5, 0.3]), 1, 1),
    }

    hybrid_df = compute_forecast_kings_target_inventory(
        pred_df,
        lead_time=lt_map,
        lead_time_keys=["store_id", "cat_id"],
        cycle_time=1,
        service_level=0.95,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        window=28,
        kings_method="trailing",
        rounding="ceil",
    )
    pure_kings_df = compute_kings_target_inventory(
        pred_df,
        lead_time=lt_map,
        lead_time_keys=["store_id", "cat_id"],
        cycle_time=1,
        service_level=0.95,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        window=28,
        method="trailing",
        rounding="ceil",
    )

    foods_mask = hybrid_df["cat_id"] == "FOODS"
    hobbies_mask = hybrid_df["cat_id"] == "HOBBIES"
    np.testing.assert_allclose(hybrid_df.loc[foods_mask, "forecast_cycle_stock"], 6.0)
    np.testing.assert_allclose(hybrid_df.loc[hobbies_mask, "forecast_cycle_stock"], 6.4)
    # Safety stock must match pure King's formula identically
    np.testing.assert_allclose(hybrid_df["kings_safety_stock"], pure_kings_df["kings_safety_stock"])
    np.testing.assert_allclose(hybrid_df["kings_sigma"], pure_kings_df["kings_sigma"])


def test_forecast_kings_matches_pure_kings_when_forecast_equals_trailing_mean():
    rows = []
    rng = np.random.default_rng(99)
    for item_id, rate in [("ITEM_1", 0.8), ("ITEM_2", 4.5)]:
        demands = rng.poisson(rate, size=65)
        for d_idx, dem in enumerate(demands, start=1):
            rows.append({"store_id": "TX_1", "item_id": item_id, "day": d_idx, "demand": int(dem)})
    history_df = pd.DataFrame(rows)
    test_df = history_df[history_df["day"] > 60].rename(columns={"demand": "target_t_plus_0"}).copy()
    lt_dist = DiscreteDistribution(np.array([0.30, 0.40, 0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.12, 0.08]), 1, 1)

    pure_ceil = compute_kings_target_inventory(
        test_df,
        lead_time=lt_dist,
        cycle_time=1,
        service_level=0.90,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        window=56,
        method="trailing",
        rounding="ceil",
    )
    # Set every daily forecast horizon equal to trailing daily mean = kings_cycle_stock / (E[L] + 1)
    exposure = lt_dist.mean() + 1.0
    mu_hist = pure_ceil["kings_cycle_stock"].to_numpy() / exposure
    fcst_df = test_df.copy()
    for h in range(14):
        fcst_df[f"target_t_plus_{h}_mu"] = mu_hist

    hybrid_ceil = resolve_target_inventory(
        fcst_df,
        policy="forecast_kings",
        lead_time=lt_dist,
        cycle_time=1,
        service_level=0.90,
        history=history_df,
        ts_id_cols=["store_id", "item_id"],
        kings_window=56,
        kings_method="trailing",
        kings_rounding="ceil",
    )
    np.testing.assert_allclose(hybrid_ceil["forecast_cycle_stock"], pure_ceil["kings_cycle_stock"])
    np.testing.assert_array_equal(hybrid_ceil["target_inventory"], pure_ceil["target_inventory"])

    # End-to-end simulation via policy='forecast_kings'
    sim_hybrid = simulate_inventory(
        fcst_df,
        lead_time=lt_dist,
        cycle_time=1,
        policy="forecast_kings",
        service_level=0.90,
        history=history_df,
        kings_window=56,
        kings_method="trailing",
        kings_rounding="ceil",
    )
    sim_pure = simulate_inventory(
        test_df,
        lead_time=lt_dist,
        cycle_time=1,
        policy="kings",
        service_level=0.90,
        history=history_df,
        kings_window=56,
        kings_method="trailing",
        kings_rounding="ceil",
    )
    assert int(sim_hybrid.summary_df["total_ordered"].iloc[0]) == int(sim_pure.summary_df["total_ordered"].iloc[0])
    assert int(sim_hybrid.summary_df["total_sold"].iloc[0]) == int(sim_pure.summary_df["total_sold"].iloc[0])

    # Horizon too short raises ValueError
    short_df = test_df.copy()
    for h in range(3):
        short_df[f"target_t_plus_{h}_mu"] = 1.0
    with pytest.raises(ValueError, match="shorter than required exposure"):
        compute_forecast_kings_target_inventory(
            short_df,
            lead_time=lt_dist,  # E[L] + 1 = 4.61 > 3
            cycle_time=1,
            service_level=0.90,
            history=history_df,
            ts_id_cols=["store_id", "item_id"],
            window=56,
        )


def test_warmup_days_eliminates_initial_burn_in_and_excludes_warmup_from_kpis():
    # Deterministic L = 7 days, constant demand = 5/day across 24 days (14 warm-up + 10 eval).
    # Starting from zero initial inventory:
    # - Without warm-up over 10 days, days 1..7 stock out completely regardless of target S.
    # - With warmup_days=14, S = 50 populates the 7-day pipeline during days 1..14 and achieves
    #   100% fill rate over scored days 15..24, while warm-up days are excluded from all KPIs.
    rows = []
    for item_id, cat_id in [("SKU_1", "FOODS"), ("SKU_2", "HOBBIES")]:
        for day in range(1, 25):
            rows.append(
                {
                    "store_id": "CA_1",
                    "cat_id": cat_id,
                    "item_id": item_id,
                    "day": day,
                    "target_t_plus_0": 5,
                    "sell_price": 10.0,
                    "purchase_cost": 4.0,
                    "shortage_penalty": 2.0,
                }
            )
    panel_df = pd.DataFrame(rows)

    high_df = panel_df.assign(target_inventory=50)
    low_df = panel_df.assign(target_inventory=10)

    # Cold start without warm-up on just the 10 evaluation days:
    eval_only_high = high_df[high_df["day"] >= 15].copy()
    cold_res = simulate_inventory(
        eval_only_high,
        lead_time=7,
        cycle_time=1,
        policy="precomputed",
        initial_inventory="zero",
        warmup_days=0,
    )
    assert float(cold_res.summary_df["fill_rate"].iloc[0]) < 0.35

    # Warm-started with 14-day burn-in:
    warm_high = simulate_inventory(
        high_df,
        lead_time=7,
        cycle_time=1,
        policy="precomputed",
        initial_inventory="zero",
        warmup_days=14,
        group_cols=["cat_id"],
        n_mc_simulations=4,
    )
    warm_low = simulate_inventory(
        low_df,
        lead_time=7,
        cycle_time=1,
        policy="precomputed",
        initial_inventory="zero",
        warmup_days=14,
        group_cols=["cat_id"],
    )

    assert warm_high.warmup_trajectory_df is not None
    assert len(warm_high.warmup_trajectory_df) == 2 * 14
    assert warm_high.warmup_trajectory_df["day"].max() == 14
    assert len(warm_high.trajectory_df) == 2 * 10
    assert warm_high.trajectory_df["day"].min() == 15
    assert int(warm_high.summary_df["n_days"].iloc[0]) == 10
    assert int(warm_high.summary_df["n_item_days"].iloc[0]) == 20
    assert int(warm_high.summary_df["total_demand"].iloc[0]) == 2 * 10 * 5
    assert float(warm_high.summary_df["fill_rate"].iloc[0]) == 1.0
    assert int(warm_high.summary_df["total_lost_sales"].iloc[0]) == 0
    assert np.all(warm_high.item_summary_df["n_days"].to_numpy() == 10)
    assert np.all(warm_high.group_summary_df["n_days"].to_numpy() == 10)
    assert int(warm_high.summarize()["n_days"].iloc[0]) == 10
    assert warm_high.mc_summary_df is not None
    mc_fr = float(warm_high.mc_summary_df.loc[warm_high.mc_summary_df["metric"] == "fill_rate", "mean"].iloc[0])
    assert mc_fr == pytest.approx(1.0)
    assert float(warm_low.summary_df["fill_rate"].iloc[0]) < float(warm_high.summary_df["fill_rate"].iloc[0])

    with pytest.raises(ValueError, match="warmup_days"):
        simulate_inventory(high_df, lead_time=7, policy="precomputed", warmup_days=-1)
    with pytest.raises(ValueError, match="strictly less"):
        simulate_inventory(high_df, lead_time=7, policy="precomputed", warmup_days=24)


def test_shared_lead_times_identical_across_policies_and_shuffled_categorical_order():
    rng = np.random.default_rng(2026)
    rows = []
    for item_id, cat_id, rate in [("ITEM_C", "HOBBIES", 1.2), ("ITEM_A", "FOODS", 3.5), ("ITEM_B", "FOODS", 0.6)]:
        demands = rng.poisson(rate, size=80)
        for day, dem in enumerate(demands, start=1):
            rows.append(
                {
                    "store_id": "WI_1",
                    "cat_id": cat_id,
                    "item_id": item_id,
                    "day": day,
                    "demand": int(dem),
                }
            )
    history_df = pd.DataFrame(rows)
    sim_df = history_df[history_df["day"] > 60].rename(columns={"demand": "target_t_plus_0"}).copy()

    lt_map = {
        ("WI_1", "FOODS"): DiscreteDistribution(np.array([0.30, 0.40, 0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.12, 0.08]), 1, 1),
        ("WI_1", "HOBBIES"): DiscreteDistribution(np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02]), 1, 1),
    }

    lt_sampler = InventorySimulator(
        lead_time=lt_map,
        lead_time_keys=["store_id", "cat_id"],
        lead_time_mode="sample",
        random_seed=77,
    )
    shared_lt = lt_sampler.sample_lead_times(sim_df, n_days=20, item_id_cols=["store_id", "item_id"])
    assert shared_lt.shape == (3, 20)

    # Policy 1: King's formula on original order
    res_kings = simulate_inventory(
        sim_df,
        lead_time=lt_map,
        lead_time_keys=["store_id", "cat_id"],
        policy="kings",
        service_level=0.95,
        history=history_df,
        kings_window=56,
        warmup_days=6,
        lead_times=shared_lt,
    )

    # Policy 2: DDLT quantile policy on shuffled DataFrame with reversed Categorical item_id dtype
    shuffled_df = sim_df.sample(frac=1.0, random_state=9).reset_index(drop=True)
    shuffled_df["item_id"] = pd.Categorical(
        shuffled_df["item_id"],
        categories=["ITEM_C", "ITEM_B", "ITEM_A"],
        ordered=True,
    )
    shuffled_df["demand_distribution"] = [
        DiscreteDistribution.from_parametric("poisson", (4.0, 0)) for _ in range(len(shuffled_df))
    ]
    res_ddlt = simulate_inventory(
        shuffled_df,
        lead_time=lt_map,
        lead_time_keys=["store_id", "cat_id"],
        policy="quantile",
        service_level=0.95,
        warmup_days=6,
        lead_times=shared_lt,
    )

    pd.testing.assert_frame_equal(
        res_kings.trajectory_df[["store_id", "item_id", "day", "lead_time_drawn"]].reset_index(drop=True),
        res_ddlt.trajectory_df[["store_id", "item_id", "day", "lead_time_drawn"]].reset_index(drop=True),
        check_categorical=False,
    )
    pd.testing.assert_frame_equal(
        res_kings.warmup_trajectory_df[["store_id", "item_id", "day", "lead_time_drawn"]].reset_index(drop=True),
        res_ddlt.warmup_trajectory_df[["store_id", "item_id", "day", "lead_time_drawn"]].reset_index(drop=True),
        check_categorical=False,
    )

    with pytest.raises(ValueError, match="lead_times"):
        simulate_inventory(
            sim_df,
            lead_time=lt_map,
            lead_time_keys=["store_id", "cat_id"],
            policy="kings",
            history=history_df,
            lead_times=shared_lt[:, :5],
        )
