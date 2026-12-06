"""Unit tests for King's newsvendor solvers, CSR-packed DDLT reuse, and XGBoostMeanForecaster."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    PackedDDLTBundle,
    XGBoostMeanForecaster,
    compute_forecast_kings_target_inventory,
    compute_kings_target_inventory,
    generate_economic_scenario,
    load_forecaster,
    resolve_target_inventory,
    simulate_inventory,
    solve_kings_newsvendor_matrix,
    solve_multi_product_newsvendor,
    solve_multi_product_newsvendor_kings,
    solve_packed_newsvendor_matrix,
)
from probabilistic_modeling.inventory.newsvendor import _ndtri_scalar_numba


def test_ndtri_numba_matches_scipy_machine_precision():
    probs = np.array([1e-12, 1e-9, 1e-6, 0.001, 0.02425, 0.1, 0.5, 0.85, 0.95, 0.97575, 0.999, 1.0 - 1e-10])
    got = np.array([_ndtri_scalar_numba(float(p)) for p in probs])
    expected = ndtri(probs)
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)


def test_newsvendor_trimmed_positive_min_support_respects_tight_budget_and_loss_leaders():
    # High-mean Poisson distributions whose trimmed PMFs have distr.min > 0:
    d_fast = DiscreteDistribution.from_parametric("poisson", (32.5, 0)) + DiscreteDistribution.from_parametric("poisson", (32.5, 0))
    d_slow = DiscreteDistribution.from_parametric("poisson", (2.0, 0))
    assert d_fast.min > 15

    # 1. Tight budget smaller than c_fast * d_fast.min must still find a feasible solution <= budget:
    q_tight = solve_multi_product_newsvendor(
        [d_fast, d_slow],
        selling_price=[4.0, 5.0],
        purchase_cost=[2.5, 2.0],
        shortage_penalty=[0.5, 1.0],
        available_budget=12.0,
        salvage_value=[2.3, 1.9],
    )
    assert float(q_tight[0] * 2.5 + q_tight[1] * 2.0) <= 12.0 + 1e-9
    assert int(q_tight[0]) == 0

    # 2. Loss-leader markdown (sell_price + shortage_penalty <= purchase_cost) receives 0 even at inf budget:
    q_ll = solve_multi_product_newsvendor(
        [d_fast, d_slow],
        selling_price=[2.0, 5.0],
        purchase_cost=[2.5, 2.0],
        shortage_penalty=[0.2, 1.0],
        available_budget=float("inf"),
        salvage_value=[2.3, 1.9],
    )
    assert int(q_ll[0]) == 0
    assert int(q_ll[1]) > 0


def test_packed_ddlt_matrix_matches_single_day_solver_bit_for_bit():
    rng = np.random.default_rng(77)
    n_items, n_days = 6, 5
    distrs = []
    for _ in range(n_items * n_days):
        d = DiscreteDistribution.from_parametric("poisson", (float(rng.uniform(0.3, 45.0)), 0))
        d._trim_pmf()
        distrs.append(d)
    packed = PackedDDLTBundle.from_distributions(distrs, n_items=n_items, n_days=n_days)

    p_cost = rng.uniform(1.0, 5.0, size=n_items)
    sell_mat = p_cost[:, None] * rng.uniform(1.25, 1.85, size=(n_items, n_days))
    sell_mat[0, 2] = 0.5 * p_cost[0]  # Clearance loss-leader on day 2
    short_pen = rng.uniform(0.0, 1.5, size=n_items)
    salvage = p_cost * rng.uniform(0.85, 0.97, size=n_items)

    for rounding in ("ceil", "round"):
        for budget in (float("inf"), 120.0, 35.0):
            got_mat, k_vec = solve_packed_newsvendor_matrix(
                packed,
                sell_price_mat=sell_mat,
                purchase_cost_vec=p_cost,
                shortage_penalty_vec=short_pen,
                available_budget=budget,
                salvage_value_vec=salvage,
                quantile_rounding=rounding,
            )
            for t in range(n_days):
                day_distrs = [distrs[i * n_days + t] for i in range(n_items)]
                exp_t = solve_multi_product_newsvendor(
                    day_distrs,
                    selling_price=sell_mat[:, t],
                    purchase_cost=p_cost,
                    shortage_penalty=short_pen,
                    available_budget=budget,
                    salvage_value=salvage,
                    quantile_rounding=rounding,
                )
                np.testing.assert_array_equal(got_mat[:, t], exp_t)
                if np.isfinite(budget):
                    assert float(np.dot(got_mat[:, t], p_cost)) <= budget + 1e-6
                    assert k_vec[t] >= 0.0


def test_kings_newsvendor_matches_homogeneous_fixed_quantile_and_respects_budgets():
    rng = np.random.default_rng(101)
    sales_rows = []
    price_rows = []
    for item_idx, (rate, base_p) in enumerate([(5.0, 3.0), (1.2, 6.0), (0.25, 9.0), (8.5, 2.0)]):
        item_id = f"ITEM_{item_idx}"
        for day in range(1, 80):
            sales_rows.append(
                {
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "dept_id": "FOODS_3",
                    "cat_id": "FOODS",
                    "item_id": item_id,
                    "day": day,
                    "demand": int(rng.poisson(rate)),
                }
            )
            price_rows.append({"store_id": "CA_1", "item_id": item_id, "day": day, "sell_price": base_p})
    sales_df = pd.DataFrame(sales_rows)
    prices_df = pd.DataFrame(price_rows)

    bundle = generate_economic_scenario(
        sales_df=sales_df,
        prices_df=prices_df,
        scenario="homogeneous_control",
        seed=42,
        train_end_day=65,
        cycle_time=1,
        homogeneous_fractile=0.90,
    )
    lt_dist = DiscreteDistribution(np.array([0.2, 0.5, 0.3]), 1, 1)

    eval_df = sales_df[sales_df["day"] > 65].rename(columns={"demand": "target_t_plus_0"}).copy()
    for h in range(5):
        eval_df[f"target_t_plus_{h}_mu"] = rng.uniform(0.2, 7.0, size=len(eval_df))
    eval_df = bundle.attach_to_panel(eval_df, prices_df=prices_df)

    for rounding in ("ceil", "round"):
        # 1. Pure King's at homogeneous alpha=0.90 and budget=inf == compute_kings_target_inventory(0.90):
        nv_k = resolve_target_inventory(
            eval_df,
            policy="newsvendor_kings",
            budget=float("inf"),
            group_cols=["store_id", "day"],
            lead_time=lt_dist,
            cycle_time=1,
            history=sales_df,
            kings_window=56,
            kings_rounding=rounding,
        )
        fix_k = compute_kings_target_inventory(
            eval_df,
            lead_time=lt_dist,
            cycle_time=1,
            service_level=0.90,
            history=sales_df,
            window=56,
            rounding=rounding,
        )
        np.testing.assert_array_equal(nv_k["target_inventory"].to_numpy(), fix_k["target_inventory"].to_numpy())

        # 2. Forecast + King's at homogeneous alpha=0.90 and budget=inf == compute_forecast_kings_target_inventory(0.90):
        nv_fk = resolve_target_inventory(
            eval_df,
            policy="newsvendor_forecast_kings",
            budget=float("inf"),
            group_cols=["store_id", "day"],
            lead_time=lt_dist,
            cycle_time=1,
            history=sales_df,
            kings_window=56,
            kings_rounding=rounding,
        )
        fix_fk = compute_forecast_kings_target_inventory(
            eval_df,
            lead_time=lt_dist,
            cycle_time=1,
            service_level=0.90,
            history=sales_df,
            window=56,
            rounding=rounding,
        )
        np.testing.assert_array_equal(nv_fk["target_inventory"].to_numpy(), fix_fk["target_inventory"].to_numpy())

    # 3. Matrix solver matches single-day King's solver under tight budget:
    tight_b = bundle.get_store_budget("CA_1", 0.65)
    nv_fk_tight = resolve_target_inventory(
        eval_df,
        policy="newsvendor_forecast_kings",
        budget={"CA_1": tight_b},
        group_cols=["store_id", "day"],
        lead_time=lt_dist,
        cycle_time=1,
        history=sales_df,
        kings_window=56,
        kings_rounding="ceil",
    ).sort_values(["item_id", "day"], ignore_index=True)

    n_items = eval_df["item_id"].nunique()
    n_days = eval_df["day"].nunique()
    mu_mat = nv_fk_tight["forecast_cycle_stock"].to_numpy().reshape(n_items, n_days)
    sig_mat = nv_fk_tight["kings_sigma"].to_numpy().reshape(n_items, n_days)
    sp_mat = nv_fk_tight["sell_price"].to_numpy().reshape(n_items, n_days)
    item0 = nv_fk_tight.drop_duplicates("item_id")
    mat_q, _ = solve_kings_newsvendor_matrix(
        mu_mat,
        sig_mat,
        sp_mat,
        item0["purchase_cost"].to_numpy(),
        item0["shortage_penalty"].to_numpy(),
        available_budget=tight_b,
        salvage_value_vec=item0["salvage_value"].to_numpy(),
        rounding="ceil",
    )
    np.testing.assert_array_equal(mat_q.ravel(), nv_fk_tight["target_inventory"].to_numpy())
    for t in range(n_days):
        assert float(np.dot(mat_q[:, t], item0["purchase_cost"].to_numpy())) <= tight_b + 1e-6


def test_xgboost_mean_forecaster_fit_predict_save_load_and_newsvendor_sim(tmp_path: Path):
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(2026)
    sales_rows = []
    price_rows = []
    for item_id, cat_id, dept_id, rate, base_p in [
        ("FAST_1", "FOODS", "FOODS_3", 6.5, 2.5),
        ("MED_1", "HOUSEHOLD", "HOUSEHOLD_1", 1.8, 5.0),
        ("SLOW_1", "HOBBIES", "HOBBIES_2", 0.2, 9.0),
    ]:
        for d in range(1, 65):
            wday = ((d - 1) % 7) + 1
            lift = 1.6 if wday in (1, 2) else 1.0
            sales_rows.append(
                {
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "cat_id": cat_id,
                    "dept_id": dept_id,
                    "item_id": item_id,
                    "day": d,
                    "demand": int(rng.poisson(rate * lift)),
                }
            )
            price_rows.append({"store_id": "CA_1", "item_id": item_id, "day": d, "sell_price": base_p})
        for d in range(65, 72):
            price_rows.append({"store_id": "CA_1", "item_id": item_id, "day": d, "sell_price": base_p})

    sales_df = pd.DataFrame(sales_rows)
    prices_df = pd.DataFrame(price_rows)
    prices_log = prices_df.copy()
    prices_log["sell_price"] = np.log1p(prices_log["sell_price"])
    cal_df = pd.DataFrame([{"day": d, "wday": ((d - 1) % 7) + 1} for d in range(1, 72)])

    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "state_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7, 28),
        num_future_targets=4,
        num_test_days=8,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        fit_historical_distributions=False,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(prices_log, "sell_price", join_on=["store_id", "item_id"], align_to_target_horizon=True)

    forecaster = XGBoostMeanForecaster(
        objective="count:poisson",
        num_valid_days=7,
        xgboost_params={"n_estimators": 60, "learning_rate": 0.1, "max_depth": 4, "device": "auto"},
    )
    forecaster.fit(ts)
    preds = forecaster.predict(ts)

    mu_cols = [f"target_t_plus_{h}_mu" for h in range(4)]
    for mc in mu_cols:
        assert mc in preds.columns
        vals = preds[mc].to_numpy()
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)

    # Fast SKU mean forecast should strictly exceed slow SKU mean forecast:
    mean_by_sku = preds.groupby("item_id", observed=True)["target_t_plus_0_mu"].mean()
    assert float(mean_by_sku["FAST_1"]) > float(mean_by_sku["MED_1"]) > float(mean_by_sku["SLOW_1"])

    # Round-trip save and universal load_forecaster:
    save_dir = tmp_path / "xgb_mean_bundle"
    forecaster.save(save_dir)
    loaded = load_forecaster(save_dir)
    assert isinstance(loaded, XGBoostMeanForecaster)
    preds2 = loaded.predict(ts)
    np.testing.assert_allclose(preds["target_t_plus_0_mu"].to_numpy(), preds2["target_t_plus_0_mu"].to_numpy(), rtol=1e-5)

    # End-to-end simulation with newsvendor_forecast_kings + synthetic economics:
    econ = generate_economic_scenario(sales_df, prices_df, scenario="retail_realistic", seed=42, train_end_day=56)
    enriched = econ.attach_to_panel(preds, prices_df=prices_df)
    sim_res = simulate_inventory(
        enriched,
        lead_time=DiscreteDistribution(np.array([0.5, 0.5]), 1, 1),
        cycle_time=1,
        policy="newsvendor_forecast_kings",
        budget={"CA_1": econ.get_store_budget("CA_1", 0.80)},
        history=sales_df,
        kings_window=28,
        kings_rounding="ceil",
        group_cols=["store_id", "day"],
    )
    assert float(sim_res.summary_df["total_operational_cost"].iloc[0]) >= 0.0
    assert np.isfinite(float(sim_res.summary_df["total_accrual_profit"].iloc[0]))
