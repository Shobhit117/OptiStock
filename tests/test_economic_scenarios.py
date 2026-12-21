import numpy as np
import pandas as pd
import pytest

from opti_stock import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    ECONOMIC_SCENARIOS,
    DiscreteDistribution,
    attach_dynamic_economics,
    generate_economic_scenario,
    generate_economic_scenario_suite,
    resolve_target_inventory,
    simulate_inventory,
    solve_multi_product_newsvendor,
    validate_economic_dataframe,
)


def _make_synthetic_m5_panel(seed: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a multi-store, multi-department synthetic panel mimicking M5 hierarchy and dynamic prices."""
    rng = np.random.default_rng(seed)
    stores = [("CA_1", "CA"), ("TX_1", "TX")]
    sku_specs = [
        ("FOODS_3_001", "FOODS_3", "FOODS", 4.5, 2.50),
        ("FOODS_3_002", "FOODS_3", "FOODS", 2.2, 1.98),
        ("FOODS_1_001", "FOODS_1", "FOODS", 1.1, 3.48),
        ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD", 3.0, 4.97),
        ("HOUSEHOLD_2_001", "HOUSEHOLD_2", "HOUSEHOLD", 0.35, 7.97),
        ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", 0.60, 12.98),
        ("HOBBIES_2_001", "HOBBIES_2", "HOBBIES", 0.12, 2.47),
        ("HOBBIES_2_002", "HOBBIES_2", "HOBBIES", 0.08, 3.97),
    ]
    n_days = 90
    sales_rows = []
    price_rows = []
    for store_id, state_id in stores:
        store_scale = 1.3 if store_id == "CA_1" else 0.8
        for item_id, dept_id, cat_id, base_rate, base_price in sku_specs:
            demands = rng.poisson(base_rate * store_scale, size=n_days)
            for day in range(1, n_days + 1):
                # Dynamic M5-like weekly promotional rollbacks on days 45..58 and 75..82:
                promo_mult = 0.85 if (45 <= day <= 58 or 75 <= day <= 82) else 1.0
                dyn_price = round(base_price * promo_mult, 2)
                sales_rows.append(
                    {
                        "store_id": store_id,
                        "state_id": state_id,
                        "item_id": item_id,
                        "dept_id": dept_id,
                        "cat_id": cat_id,
                        "day": day,
                        "demand": int(demands[day - 1]),
                    }
                )
                price_rows.append(
                    {
                        "store_id": store_id,
                        "item_id": item_id,
                        "day": day,
                        "sell_price": dyn_price,
                    }
                )
    return pd.DataFrame(sales_rows), pd.DataFrame(price_rows)


def test_all_five_scenarios_validate_and_order_critical_fractiles():
    sales_df, prices_df = _make_synthetic_m5_panel(seed=10)
    suite = generate_economic_scenario_suite(
        sales_df=sales_df,
        prices_df=prices_df,
        scenarios=ECONOMIC_SCENARIOS,
        seeds=[42],
        train_end_day=70,
        cycle_time=1,
        lead_time=DiscreteDistribution(np.array([0.2, 0.5, 0.3]), 1, 1),
    )
    assert len(suite) == len(ECONOMIC_SCENARIOS)

    medians = {}
    spreads = {}
    for scen in ECONOMIC_SCENARIOS:
        bundle = suite[(scen, 42)]
        info = validate_economic_dataframe(bundle.sku_economics_df)
        assert info["valid"] is True
        cf = bundle.sku_economics_df["unconstrained_crit_fractile"].to_numpy()
        medians[scen] = float(np.median(cf))
        spreads[scen] = float(np.quantile(cf, 0.95) - np.quantile(cf, 0.05))
        assert set(bundle.store_budgets_df["store_id"]) == {"CA_1", "TX_1"}
        assert len(bundle.store_budgets_df) == 2 * len(DEFAULT_BUDGET_TIGHTNESS_GRID)

    # Homogeneous control has exact 0.90 reference critical fractile on every SKU-store:
    hc_cf = suite[("homogeneous_control", 42)].sku_economics_df["unconstrained_crit_fractile"].to_numpy()
    assert np.allclose(hc_cf, 0.90, atol=1e-10)

    # Scenario ordering of critical fractiles: perishable < retail_realistic < service_critical
    assert medians["perishable_high_holding"] < medians["retail_realistic"] < medians["service_critical_high_penalty"]
    # High-contrast portfolio exhibits wide cross-SKU dispersion
    assert spreads["high_contrast_portfolio"] > 0.15

    # Higher-volume store CA_1 receives a strictly higher causal reference budget than TX_1
    b_df = suite[("retail_realistic", 42)].store_budgets_df
    b_ca = float(b_df.loc[b_df["store_id"] == "CA_1", "reference_budget"].iloc[0])
    b_tx = float(b_df.loc[b_df["store_id"] == "TX_1", "reference_budget"].iloc[0])
    assert b_ca > b_tx > 0.0


def test_homogeneous_control_matches_fixed_quantile_ddlt_exactly():
    """Scientific control check: at beta=inf and reference prices, Newsvendor == fixed-quantile DDLT."""
    sales_df, prices_df = _make_synthetic_m5_panel(seed=21)
    # Keep prices constant at reference so dynamic_crit_fractile == 0.90 everywhere
    const_prices = prices_df.copy()
    const_prices["sell_price"] = const_prices.groupby(["store_id", "item_id"])["sell_price"].transform("max")

    bundle = generate_economic_scenario(
        sales_df=sales_df,
        prices_df=const_prices,
        scenario="homogeneous_control",
        seed=42,
        train_end_day=70,
        cycle_time=1,
        homogeneous_fractile=0.90,
    )

    test_rows = sales_df[sales_df["day"] == 71][["store_id", "item_id", "day", "demand"]].copy()
    test_rows = test_rows.rename(columns={"demand": "target_t_plus_0"})
    test_rows = bundle.attach_to_panel(test_rows, prices_df=const_prices)
    test_rows["demand_distribution"] = [
        DiscreteDistribution.from_parametric("poisson", (float(idx + 1), 0))
        for idx in range(len(test_rows))
    ]

    nv_df = resolve_target_inventory(
        test_rows,
        policy="newsvendor",
        budget=float("inf"),
        group_cols=["store_id", "day"],
    )
    qt_df = resolve_target_inventory(
        test_rows,
        policy="quantile",
        service_level=0.90,
        quantile_rounding="ceil",
    )
    assert np.array_equal(nv_df["target_inventory"].to_numpy(), qt_df["target_inventory"].to_numpy())


def test_causal_no_leakage_from_future_demand_or_future_prices():
    sales_df, prices_df = _make_synthetic_m5_panel(seed=99)
    b1 = generate_economic_scenario(sales_df, prices_df, scenario="retail_realistic", seed=7, train_end_day=60)

    # Corrupt all post-cutoff (day > 60) demand and prices massively:
    sales_mut = sales_df.copy()
    prices_mut = prices_df.copy()
    sales_mut.loc[sales_mut["day"] > 60, "demand"] = 9999
    prices_mut.loc[prices_mut["day"] > 60, "sell_price"] = 0.01

    b2 = generate_economic_scenario(sales_mut, prices_mut, scenario="retail_realistic", seed=7, train_end_day=60)
    pd.testing.assert_frame_equal(b1.sku_economics_df, b2.sku_economics_df)
    pd.testing.assert_frame_equal(b1.store_budgets_df, b2.store_budgets_df)


def test_dynamic_prices_clearance_guard_and_accrual_cost_simulation():
    sales_df, prices_df = _make_synthetic_m5_panel(seed=55)
    bundle = generate_economic_scenario(
        sales_df=sales_df,
        prices_df=prices_df,
        scenario="retail_realistic",
        seed=42,
        train_end_day=70,
        cycle_time=1,
    )

    eval_df = sales_df[sales_df["day"] > 70].rename(columns={"demand": "target_t_plus_0"}).copy()
    # Inject an extreme unseen out-of-sample clearance markdown on one SKU on day 80 (sell_price = $0.02 < cost):
    prices_dyn = prices_df.copy()
    prices_dyn.loc[
        (prices_dyn["store_id"] == "CA_1") & (prices_dyn["item_id"] == "HOBBIES_1_001") & (prices_dyn["day"] == 80),
        "sell_price",
    ] = 0.02

    # Also verify log1p price decoding works seamlessly:
    prices_log = prices_dyn.copy()
    prices_log["sell_price"] = np.log1p(prices_log["sell_price"])

    enriched = bundle.attach_to_panel(eval_df, prices_df=prices_log, price_is_log1p=True)
    enriched["demand_distribution"] = [
        DiscreteDistribution.from_parametric("poisson", (2.5, 0)) for _ in range(len(enriched))
    ]

    # On the extreme clearance row, dynamic_crit_fractile must be 0.0 (no negative/negative sign flip!):
    clearance_row = enriched[
        (enriched["store_id"] == "CA_1") & (enriched["item_id"] == "HOBBIES_1_001") & (enriched["day"] == 80)
    ]
    assert float(clearance_row["dynamic_crit_fractile"].iloc[0]) == 0.0

    # Verify solver directly assigns 0 units to the loss-leader SKU even under infinite budget:
    day80_ca = enriched[(enriched["store_id"] == "CA_1") & (enriched["day"] == 80)].reset_index(drop=True)
    q_opt = solve_multi_product_newsvendor(
        day80_ca["demand_distribution"],
        day80_ca["sell_price"].to_numpy(),
        day80_ca["purchase_cost"].to_numpy(),
        day80_ca["shortage_penalty"].to_numpy(),
        available_budget=float("inf"),
        salvage_value=day80_ca["salvage_value"].to_numpy(),
    )
    ll_idx = day80_ca.index[day80_ca["item_id"] == "HOBBIES_1_001"][0]
    assert int(q_opt[ll_idx]) == 0

    # Simulate end-to-end with per-store tight budgets (beta = 0.65) vs unconstrained (beta = inf):
    tight_budgets = {
        st: bundle.get_store_budget(st, 0.65) for st in ("CA_1", "TX_1")
    }
    sim_unc = simulate_inventory(
        enriched,
        lead_time=2,
        cycle_time=1,
        policy="newsvendor",
        budget=float("inf"),
        group_cols=["store_id", "day"],
    )
    sim_tight = simulate_inventory(
        enriched,
        lead_time=2,
        cycle_time=1,
        policy="newsvendor",
        budget=tight_budgets,
        group_cols=["store_id", "day"],
    )

    # Tight budget strictly reduces average target inventory and respects per-store daily target spend cap:
    assert float(sim_tight.summary_df["avg_target_inventory"].iloc[0]) < float(
        sim_unc.summary_df["avg_target_inventory"].iloc[0]
    )
    tr_tight = sim_tight.trajectory_df
    for (st, _day), g in tr_tight.groupby(["store_id", "day"], observed=True):
        target_spend = float(np.sum(g["target_inventory"].to_numpy() * g["purchase_cost"].to_numpy()))
        assert target_spend <= tight_budgets[st] + 1e-6

    # Verify exact accrual and operational cost accounting identities:
    summ = sim_tight.summary_df.iloc[0]
    for col in (
        "total_cogs_sold",
        "total_lost_margin_cost",
        "total_underage_cost",
        "total_operational_cost",
        "total_accrual_profit",
        "operational_cost_pct_rev",
    ):
        assert col in sim_tight.summary_df.columns

    assert np.isclose(
        summ["total_underage_cost"],
        summ["total_lost_margin_cost"] + summ["total_shortage_cost"],
        atol=0.05,
    )
    assert np.isclose(
        summ["total_operational_cost"],
        summ["total_holding_cost"] + summ["total_underage_cost"],
        atol=0.05,
    )
    assert np.isclose(
        summ["total_accrual_profit"],
        summ["total_revenue"] - summ["total_cogs_sold"] - summ["total_holding_cost"] - summ["total_shortage_cost"],
        atol=0.05,
    )


def test_synthetic_shelf_life_generation_and_end_to_end_perishable_simulation():
    from opti_stock import NewsvendorPolicy

    sales_df, prices_df = _make_synthetic_m5_panel(seed=321)

    suite_sl = generate_economic_scenario_suite(
        sales_df=sales_df,
        prices_df=prices_df,
        scenarios=ECONOMIC_SCENARIOS,
        seeds=[42, 43, 44],
        train_end_day=70,
        cycle_time=1,
        include_shelf_life=True,
    )

    for scen in ECONOMIC_SCENARIOS:
        b = suite_sl[(scen, 42)]
        assert b.include_shelf_life is True
        df_ec = b.sku_economics_df
        info = validate_economic_dataframe(df_ec)
        assert info["valid"] is True
        for col in (
            "is_perishable",
            "shelf_life_days",
            "shelf_life_periods",
            "expiration_salvage_value",
            "cycle_holding_cost",
        ):
            assert col in df_ec.columns

        # Physical shelf life is consistent across stores for the same item_id:
        per_item_nunique = df_ec.groupby("item_id")["shelf_life_periods"].nunique()
        assert int(per_item_nunique.max()) == 1

        # Durable departments (HOUSEHOLD_2, HOBBIES_1) have shelf_life_periods == 0 in realistic scenarios:
        if scen != "homogeneous_control" and scen != "high_contrast_portfolio":
            dur = df_ec[df_ec["dept_id"].isin(["HOUSEHOLD_2", "HOBBIES_1"])]
            assert np.all(dur["shelf_life_periods"].to_numpy() == 0)
            assert not np.any(dur["is_perishable"].to_numpy())

        # Perishable rows satisfy shelf_life_periods >= cycle_time + 1 and low disposal salvage < purchase_cost:
        per_rows = df_ec[df_ec["is_perishable"]]
        if not per_rows.empty:
            assert np.all(per_rows["shelf_life_periods"].to_numpy() >= 2)
            assert np.all(per_rows["salvage_value"].to_numpy() < 0.90 * per_rows["purchase_cost"].to_numpy())

    # Scenario ordering across pooled seeds: perishable_high_holding has strictly shorter shelf life than service_critical:
    ec_per = pd.concat([suite_sl[("perishable_high_holding", s)].sku_economics_df for s in (42, 43, 44)], ignore_index=True)
    ec_srv = pd.concat([suite_sl[("service_critical_high_penalty", s)].sku_economics_df for s in (42, 43, 44)], ignore_index=True)
    f_per = ec_per[ec_per["is_perishable"]]["shelf_life_days"].median()
    f_srv = ec_srv[ec_srv["is_perishable"]]["shelf_life_days"].median()
    assert f_per < f_srv

    # End-to-end panel attachment + NewsvendorPolicy(shelf_life="shelf_life_periods") + FIFO simulation:
    b_real = suite_sl[("perishable_high_holding", 42)]
    eval_df = sales_df[sales_df["day"] > 70].rename(columns={"demand": "target_t_plus_0"}).copy()
    panel = b_real.attach_to_panel(eval_df, prices_df=prices_df)
    panel["demand_distribution"] = [
        DiscreteDistribution.from_parametric("poisson", (3.5, 0)) for _ in range(len(panel))
    ]
    panel["best_fit"] = "poisson"
    panel["distr_param_0"] = 2.0
    panel["distr_param_1"] = 0.0

    tight_budgets = {st: b_real.get_store_budget(st, 0.75) for st in ("CA_1", "TX_1")}
    pol_sl = NewsvendorPolicy(
        budget=tight_budgets,
        shelf_life="shelf_life_periods",
        holding_cost="cycle_holding_cost",
        opt_method="highs",
    )
    sim_sl = simulate_inventory(
        panel,
        lead_time=1,
        cycle_time=1,
        policy=pol_sl,
        shelf_life="shelf_life_periods",
        group_cols=["store_id", "day"],
    )
    assert "expired" in sim_sl.trajectory_df.columns
    assert "spoilage_cost" in sim_sl.trajectory_df.columns
    for (st, _d), grp in sim_sl.trajectory_df.groupby(["store_id", "day"], observed=True):
        spend_t = float(np.sum(grp["target_inventory"].to_numpy() * grp["purchase_cost"].to_numpy()))
        assert spend_t <= tight_budgets[st] + 1e-6


def test_exposure_holding_horizon_and_backlog_type2_fill_rate():
    sales_df, prices_df = _make_synthetic_m5_panel(seed=77)
    lt_long = DiscreteDistribution(np.array([0.3, 0.4, 0.3]), 6, 1)  # E[L] = 7.0, E[L] + R = 8.0

    b_rev = generate_economic_scenario(
        sales_df=sales_df,
        prices_df=prices_df,
        scenario="perishable_high_holding",
        seed=42,
        train_end_day=70,
        cycle_time=1,
        lead_time=lt_long,
        holding_horizon="review",
    )
    b_exp = generate_economic_scenario(
        sales_df=sales_df,
        prices_df=prices_df,
        scenario="perishable_high_holding",
        seed=42,
        train_end_day=70,
        cycle_time=1,
        lead_time=lt_long,
        holding_horizon="exposure",
    )
    ec_rev = b_rev.sku_economics_df
    ec_exp = b_exp.sku_economics_df

    # Physical daily holding cost and purchase cost remain bit-for-bit identical:
    np.testing.assert_allclose(ec_rev["unit_holding_cost"], ec_exp["unit_holding_cost"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ec_rev["purchase_cost"], ec_exp["purchase_cost"], rtol=0, atol=1e-12)

    # Exposure holding overage cost equals h * (E[L] + R) = 8 * h (even when > purchase_cost -> v < 0):
    expected_co = 8.0 * ec_exp["unit_holding_cost"].to_numpy()
    actual_co = (ec_exp["purchase_cost"] - ec_exp["salvage_value"]).to_numpy()
    np.testing.assert_allclose(actual_co, expected_co, rtol=1e-5)
    assert np.all(ec_exp["unconstrained_crit_fractile"].to_numpy() < ec_rev["unconstrained_crit_fractile"].to_numpy())
    assert validate_economic_dataframe(ec_exp)["valid"] is True

    # Type-2 immediate fill rate under allow_backlog=True stays strictly in [0, 1) when backorders occur:
    eval_df = sales_df[sales_df["day"] > 70].rename(columns={"demand": "target_t_plus_0"}).copy()
    eval_df["target_inventory"] = 2  # tight fixed base-stock forcing recurring backorders
    sim_bl = simulate_inventory(
        eval_df,
        lead_time=2,
        cycle_time=1,
        policy="precomputed",
        initial_inventory=0,
        warmup_periods=5,
        allow_backlog=True,
    )
    fr_bl = float(sim_bl.summary_df["fill_rate"].iloc[0])
    tot_sold_bl = int(sim_bl.summary_df["total_sold"].iloc[0])
    tot_imm_bl = int(sim_bl.summary_df["total_immediate_sold"].iloc[0])
    assert 0.0 <= fr_bl < 1.0
    assert tot_sold_bl > tot_imm_bl

