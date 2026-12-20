from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from opti_stock import (
    ECONOMIC_SCENARIOS,
    ContinuousQuantileDistribution,
    DiscreteDistribution,
    GaussianDemandDistribution,
    NewsvendorPolicy,
    NewsvendorResult,
    build_perishable_mixture_distribution,
    build_shelf_life_distribution,
    compute_shelf_life_demand,
    generate_economic_scenario_suite,
    resolve_target_inventory,
    simulate_inventory,
    solve_constrained_newsvendor,
    solve_constrained_newsvendor_kings,
    solve_multi_product_newsvendor,
)


def _sample_portfolio():
    dists = [
        DiscreteDistribution.from_parametric("poisson", (12.0, 0)),
        DiscreteDistribution.from_parametric("nbinom", (4.0, 0.35, 0)),
        DiscreteDistribution.from_parametric("hurdle_poisson", (0.7, 8.0, 0)),
        DiscreteDistribution.from_parametric("poisson", (5.0, 0)),
        DiscreteDistribution.from_parametric("nbinom", (6.0, 0.4, 0)),
    ]
    sell_price = np.array([25.0, 18.0, 30.0, 12.0, 22.0])
    purchase_cost = np.array([10.0, 8.0, 12.0, 7.0, 9.0])
    shortage_penalty = np.array([4.0, 2.0, 6.0, 1.0, 3.0])
    salvage_value = np.array([2.0, 1.0, 3.0, 0.5, 1.5])
    return dists, sell_price, purchase_cost, shortage_penalty, salvage_value


def test_single_budget_equivalence_with_legacy_solver():
    dists, sp, pc, sh, sv = _sample_portfolio()

    for budget in [np.inf, 500.0, 260.0, 110.0]:
        for rounding in ("ceil", "round"):
            x_legacy = solve_multi_product_newsvendor(
                dists, sp, pc, sh, available_budget=budget, salvage_value=sv, quantile_rounding=rounding
            )
            res_unpolished = solve_constrained_newsvendor(
                dists,
                sp,
                pc,
                sh,
                salvage_value=sv,
                available_budget=budget,
                quantile_rounding=rounding,
                polish_discrete=False,
            )
            assert isinstance(res_unpolished, NewsvendorResult)
            assert res_unpolished.is_feasible
            assert res_unpolished.status == "optimal"
            assert res_unpolished.x.dtype == np.int64
            np.testing.assert_array_equal(res_unpolished.x, x_legacy)

            res_polished = solve_constrained_newsvendor(
                dists,
                sp,
                pc,
                sh,
                salvage_value=sv,
                available_budget=budget,
                quantile_rounding=rounding,
                polish_discrete=True,
            )
            assert res_polished.is_feasible
            if np.isfinite(budget):
                assert float(pc @ res_polished.x) <= budget + 1e-9
            assert res_polished.expected_cost <= res_unpolished.expected_cost + 1e-9


def test_standalone_multi_constraint_with_xmin_auto_lagrangian_and_highs_agree():
    dists, sp, pc, sh, sv = _sample_portfolio()
    # 3 linear constraints:
    # Row 0: purchasing budget (sum c_i x_i <= 340)
    # Row 1: shelf volume m^3 (sum vol_i x_i <= 55)
    # Row 2: cold-storage weight kg (sum wt_i x_i <= 95)
    vol = np.array([1.2, 2.0, 1.5, 0.8, 1.8])
    wt = np.array([2.5, 3.0, 2.0, 1.5, 3.5])
    A = np.vstack([pc, vol, wt])
    b = np.array([340.0, 55.0, 95.0])
    x_min = np.array([5, 3, 4, 2, 3])

    res_auto = solve_constrained_newsvendor(
        dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, method="auto"
    )
    res_highs = solve_constrained_newsvendor(
        dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, method="highs"
    )
    res_lag = solve_constrained_newsvendor(
        dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, method="lagrangian"
    )

    for res in (res_auto, res_highs, res_lag):
        assert res.is_feasible
        assert res.status == "optimal"
        assert res.x.dtype == np.int64
        assert np.all(res.x >= x_min)
        assert np.all(A @ res.x <= b + 1e-7)
        assert np.all(res.dual_variables >= -1e-12)
        assert res.max_violation <= 1e-7

    # Hybrid auto and exact HiGHS MILP should match expected cost within < 0.5%:
    rel_gap_auto = abs(res_auto.expected_cost - res_highs.expected_cost) / max(1.0, abs(res_highs.expected_cost))
    rel_gap_lag = abs(res_lag.expected_cost - res_highs.expected_cost) / max(1.0, abs(res_highs.expected_cost))
    assert rel_gap_auto < 0.005
    assert rel_gap_lag < 0.015


def test_infeasibility_detection_across_box_nonneg_and_mixed_sign_constraints():
    dists, sp, pc, sh, sv = _sample_portfolio()

    # 1. Non-negative A where A @ x_min > b:
    x_min_heavy = np.array([15, 10, 10, 10, 10])  # min spend = 150 + 80 + 120 + 70 + 90 = 510 > 300
    res_inf1 = solve_constrained_newsvendor(
        dists, sp, pc, sh, sv, A=pc[None, :], b=np.array([300.0]), x_min=x_min_heavy
    )
    assert not res_inf1.is_feasible
    assert res_inf1.status == "infeasible"
    assert np.all(np.isnan(res_inf1.x))
    assert np.isclose(res_inf1.max_violation, 210.0)

    with pytest.raises(ValueError, match="Infeasible"):
        solve_constrained_newsvendor(
            dists,
            sp,
            pc,
            sh,
            sv,
            A=pc[None, :],
            b=np.array([300.0]),
            x_min=x_min_heavy,
            raise_on_infeasible=True,
        )

    # 2. Case-pack lattice rounding makes x_lb > x_ub (x_min=7, x_max=10, case_pack=6 -> x_lb=12 > x_ub=6):
    res_inf2 = solve_constrained_newsvendor(
        dists[:2], sp[:2], pc[:2], sh[:2], sv[:2], x_min=[7, 0], x_max=[10, 20], case_pack=[6, 6]
    )
    assert not res_inf2.is_feasible
    assert res_inf2.status == "infeasible"

    # 3. Mixed-sign contradictory linear constraints: x_0 + x_1 <= 10 and -x_0 - x_1 <= -15 (x_0 + x_1 >= 15):
    A_contradict = np.array([[1.0, 1.0], [-1.0, -1.0]])
    b_contradict = np.array([10.0, -15.0])
    res_inf3 = solve_constrained_newsvendor(
        dists[:2], sp[:2], pc[:2], sh[:2], sv[:2], A=A_contradict, b=b_contradict, method="auto"
    )
    assert not res_inf3.is_feasible
    assert res_inf3.status == "infeasible"

    # 4. LP-feasible fractional region (2 <= x_0 <= 4) that is infeasible on case_pack=6 lattice {0, 6, 12, ...}:
    A_lat_gap = np.array([[1.0, 0.0], [-1.0, 0.0]])
    b_lat_gap = np.array([4.0, -2.0])  # requires 2 <= x_0 <= 4, impossible when x_0 in {0, 6, ...}!
    res_inf4 = solve_constrained_newsvendor(
        dists[:2],
        sp[:2],
        pc[:2],
        sh[:2],
        sv[:2],
        A=A_lat_gap,
        b=b_lat_gap,
        case_pack=[6, 6],
        method="auto",
    )
    assert not res_inf4.is_feasible
    assert res_inf4.status == "infeasible"
    assert res_inf4.method_used == "highs_milp"


def test_case_packs_with_xmin_and_continuous_distributions():
    dists, sp, pc, sh, sv = _sample_portfolio()
    packs = np.array([6, 12, 4, 5, 3])
    x_min = np.array([7, 1, 5, 0, 4])  # effective lattice floors: [12, 12, 8, 0, 6]
    A = np.vstack([pc, np.ones(5)])
    b = np.array([420.0, 46.0])

    for m in ("auto", "highs"):
        res = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, case_pack=packs, method=m
        )
        assert res.is_feasible
        assert np.all(res.x >= np.array([12, 12, 8, 0, 6]))
        assert np.all(res.x % packs == 0)
        assert np.all(A @ res.x <= b + 1e-7)

    # Continuous mode with ContinuousQuantileDistribution + GaussianDemandDistribution:
    levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
    cont_dists = [
        ContinuousQuantileDistribution(levels, [3.0, 6.0, 10.0, 15.0, 21.0, 30.0]),
        GaussianDemandDistribution(mu=14.0, sigma=4.5),
        ContinuousQuantileDistribution(levels, [1.0, 3.0, 6.0, 10.0, 15.0, 22.0]),
    ]
    A_c = np.array([[10.0, 8.0, 12.0], [1.5, 2.0, 1.0]])
    b_c = np.array([220.0, 42.0])
    res_c_auto = solve_constrained_newsvendor(
        cont_dists,
        selling_price=[24.0, 19.0, 28.0],
        purchase_cost=[10.0, 8.0, 12.0],
        shortage_penalty=[3.0, 2.0, 5.0],
        A=A_c,
        b=b_c,
        x_min=[4.0, 3.0, 2.0],
        quantile_rounding="none",
        method="auto",
    )
    res_c_highs = solve_constrained_newsvendor(
        cont_dists,
        selling_price=[24.0, 19.0, 28.0],
        purchase_cost=[10.0, 8.0, 12.0],
        shortage_penalty=[3.0, 2.0, 5.0],
        A=A_c,
        b=b_c,
        x_min=[4.0, 3.0, 2.0],
        quantile_rounding="none",
        method="highs",
    )
    assert res_c_auto.is_feasible and res_c_highs.is_feasible
    assert res_c_auto.x.dtype == np.float64
    assert np.all(A_c @ res_c_auto.x <= b_c + 1e-4)
    np.testing.assert_allclose(res_c_auto.expected_cost, res_c_highs.expected_cost, rtol=2e-3)


def test_shelf_life_perishability_fallback_convolution_and_clt_approximation():
    # 1. Shorter shelf life reduces optimal target inventory monotonically:
    d_period = DiscreteDistribution.from_parametric("poisson", (6.0, 0))
    d_ddlt = d_period + d_period  # 2-day protection window, mean = 12

    sl_2 = build_shelf_life_distribution(d_period, shelf_life=2, clt_threshold=30)
    sl_4 = build_shelf_life_distribution(d_period, shelf_life=4, clt_threshold=30)
    sl_40 = build_shelf_life_distribution(d_period, shelf_life=40, clt_threshold=30)
    assert isinstance(sl_2, DiscreteDistribution)
    assert isinstance(sl_4, DiscreteDistribution)
    assert isinstance(sl_40, GaussianDemandDistribution)
    assert np.isclose(sl_40.mu, 40.0 * d_period.mean())
    assert np.isclose(sl_40.sigma, np.sqrt(40.0 * d_period.variance()))

    r_sl2 = solve_constrained_newsvendor([d_ddlt], [15.0], [10.0], [1.0], [0.0], shelf_life_distributions=[sl_2], holding_cost=[0.2])
    r_sl4 = solve_constrained_newsvendor([d_ddlt], [15.0], [10.0], [1.0], [0.0], shelf_life_distributions=[sl_4], holding_cost=[0.2])
    r_sl40 = solve_constrained_newsvendor([d_ddlt], [15.0], [10.0], [1.0], [0.0], shelf_life_distributions=[sl_40], holding_cost=[0.2])
    r_inf = solve_constrained_newsvendor([d_ddlt], [15.0], [10.0], [1.0], [0.0], shelf_life_distributions=[None], holding_cost=[0.2])

    assert r_sl2.x[0] <= r_sl4.x[0] <= r_sl40.x[0]
    # Long shelf life (40 days, mean 240 >> DDLT mean 12) has ~0 expiration risk, so carrying only holding_cost=0.2
    # allows higher stock than single-period salvage write-off (10.0):
    assert r_sl2.x[0] <= r_inf.x[0] < r_sl40.x[0]

    # 2. Boundary agreement between exact L-fold discrete convolution and CLT Gaussian at L = 25:
    sl_25_exact = build_shelf_life_distribution(d_period, shelf_life=25, clt_threshold=30)
    sl_25_clt = build_shelf_life_distribution(d_period, shelf_life=25, clt_threshold=20)
    assert isinstance(sl_25_exact, DiscreteDistribution)
    assert isinstance(sl_25_clt, GaussianDemandDistribution)
    assert np.isclose(sl_25_exact.mean(), sl_25_clt.mean(), rtol=1e-3)
    assert np.isclose(sl_25_exact.variance(), sl_25_clt.variance(), rtol=1e-2)
    assert abs(float(sl_25_exact.quantile(0.90)[0]) - float(sl_25_clt.quantile(0.90)[0])) <= 1.5

    # 3. compute_shelf_life_demand on GLM DataFrame with shelf_life > horizon (best_fit fallback + CLT):
    # Horizon H = 3 (target_t_plus_0..2), row 0: L = 5 (< 10 -> exact convolution with 2 fallback days),
    # row 1: L = 15 (>= 10 -> CLT Gaussian summing 3 forecast days + 12 fallback days),
    # row 2: L = 0 (non-perishable -> None).
    glm_df = pd.DataFrame(
        {
            "item_id": ["fresh_berry", "yogurt", "canned_beans"],
            "shelf_life_days": [5, 15, 0],
            "target_t_plus_0_mu": [4.0, 5.0, 3.0],
            "target_t_plus_1_mu": [4.5, 5.5, 3.0],
            "target_t_plus_2_mu": [5.0, 6.0, 3.0],
            "target_t_plus_0_alpha": [0.0, 0.2, 0.0],
            "target_t_plus_1_alpha": [0.0, 0.2, 0.0],
            "target_t_plus_2_alpha": [0.0, 0.2, 0.0],
            "best_fit": ["poisson", "poisson", "poisson"],
            "distr_param_0": [3.5, 4.0, 3.0],
            "distr_param_1": [0.0, 0.0, 0.0],
        }
    )
    sl_df = compute_shelf_life_demand(glm_df, shelf_life="shelf_life_days", clt_threshold=10)
    d0, d1, d2 = sl_df["shelf_life_distribution"].tolist()
    assert isinstance(d0, DiscreteDistribution)
    assert isinstance(d1, GaussianDemandDistribution)
    assert d2 is None
    # Row 0 expected mean = (4.0 + 4.5 + 5.0) + 2 * 3.5 = 20.5:
    assert np.isclose(d0.mean(), 20.5, atol=1e-2)
    # Row 1 expected mean = (5.0 + 5.5 + 6.0) + 12 * 4.0 = 64.5:
    # Row 1 expected var = sum_{m in [5, 5.5, 6]} m*(1 + 0.2*m) + 12 * 4.0 = (5*2.0 + 5.5*2.1 + 6*2.2) + 48 = 34.75 + 48 = 82.75
    assert np.isclose(d1.mu, 64.5, atol=1e-6)
    assert np.isclose(d1.sigma, np.sqrt(82.75), atol=1e-4)

    # 4. compute_shelf_life_demand on Multi-Quantile DataFrame (both convolution and CLT):
    q_df = pd.DataFrame(
        {
            "item_id": ["q_short", "q_long"],
            "shelf_life_days": [3, 12],
            "target_t_plus_0_q0.1": [1.0, 2.0],
            "target_t_plus_0_q0.5": [4.0, 5.0],
            "target_t_plus_0_q0.9": [8.0, 9.0],
            "target_t_plus_1_q0.1": [1.0, 2.0],
            "target_t_plus_1_q0.5": [4.0, 5.0],
            "target_t_plus_1_q0.9": [8.0, 9.0],
            "best_fit": ["poisson", "poisson"],
            "distr_param_0": [4.0, 5.0],
            "distr_param_1": [0.0, 0.0],
        }
    )
    sl_q_df = compute_shelf_life_demand(q_df, shelf_life="shelf_life_days", clt_threshold=10)
    qd0, qd1 = sl_q_df["shelf_life_distribution"].tolist()
    assert isinstance(qd0, DiscreteDistribution)
    assert isinstance(qd1, GaussianDemandDistribution)
    assert qd0.mean() > 10.0
    assert qd1.mu > 50.0


def test_newsvendor_policy_and_simulation_end_to_end_integration():
    d_fast = DiscreteDistribution.from_parametric("poisson", (8.0, 0))
    d_slow = DiscreteDistribution.from_parametric("poisson", (3.0, 0))

    rows = []
    for day in range(1, 7):
        for sku_id, d_ddlt, sp, pc, sh, vol, sl_days, xmin_i in [
            ("fresh_1", d_fast, 20.0, 8.0, 3.0, 2.0, 3, 4),
            ("fresh_2", d_slow, 15.0, 6.0, 2.0, 1.5, 5, 2),
            ("dry_3", d_fast, 16.0, 7.0, 2.0, 2.5, 0, 6),
        ]:
            rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": sku_id,
                    "day": day,
                    "target_t_plus_0": 4 if "1" in sku_id or "3" in sku_id else 2,
                    "demand_distribution": d_ddlt,
                    "sell_price": sp,
                    "purchase_cost": pc,
                    "shortage_penalty": sh,
                    "salvage_value": 1.0,
                    "unit_volume": vol,
                    "shelf_life_days": sl_days,
                    "min_target": xmin_i,
                    "best_fit": "poisson",
                    "distr_param_0": 4.0 if "1" in sku_id or "3" in sku_id else 1.5,
                    "distr_param_1": 0.0,
                }
            )
    df = pd.DataFrame(rows)

    policy = NewsvendorPolicy(
        budget=180.0,
        constraints={"unit_volume": 48.0},
        x_min="min_target",
        case_pack=2,
        shelf_life="shelf_life_days",
        holding_cost=0.15,
        opt_method="auto",
    )

    resolved = resolve_target_inventory(df, policy=policy, group_cols=["store_id", "day"])
    for (_st, _d), g in resolved.groupby(["store_id", "day"]):
        t_inv = g["target_inventory"].to_numpy()
        assert np.all(t_inv >= g["min_target"].to_numpy())
        assert np.all(t_inv % 2 == 0)
        assert float(np.sum(t_inv * g["purchase_cost"].to_numpy())) <= 180.0 + 1e-6
        assert float(np.sum(t_inv * g["unit_volume"].to_numpy())) <= 48.0 + 1e-6

    # Run full simulation with order-level min_order_qty=6, case_pack=6, and FIFO shelf_life:
    sim_res = simulate_inventory(
        df,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        lead_time=1,
        cycle_time=1,
        policy=policy,
        min_order_qty=6,
        case_pack=6,
        shelf_life="shelf_life_days",
        initial_inventory="target_period_0",
    )
    traj = sim_res.trajectory_df
    assert len(traj) == len(df)
    assert "expired" in traj.columns
    assert "pipeline_value" in traj.columns
    for q in traj["order_placed"].to_numpy():
        assert q == 0 or (q >= 6 and q % 6 == 0)


def test_discrete_cdf_oda_matches_highs_milp_and_certifies_duality_gap():
    rng = np.random.default_rng(123)
    n_skus = 30
    dists = []
    for i in range(n_skus):
        kind = i % 4
        if kind == 0:
            dists.append(DiscreteDistribution.from_parametric("poisson", (float(rng.uniform(2.0, 18.0)), 0)))
        elif kind == 1:
            dists.append(DiscreteDistribution.from_parametric("nbinom", (float(rng.uniform(2.0, 8.0)), 0.35, 0)))
        elif kind == 2:
            dists.append(DiscreteDistribution.from_parametric("hurdle_poisson", (0.55, float(rng.uniform(1.5, 9.0)), 0)))
        else:
            dists.append(DiscreteDistribution.from_parametric("hurdle_nbinom", (0.45, 3.0, 0.4, 0)))

    pc = rng.uniform(4.0, 15.0, size=n_skus)
    sp = pc * rng.uniform(1.35, 2.20, size=n_skus)
    sh = pc * rng.uniform(0.10, 0.50, size=n_skus)
    sv = pc * rng.uniform(0.05, 0.25, size=n_skus)
    vol = rng.uniform(0.5, 3.0, size=n_skus)
    wt = rng.uniform(1.0, 5.0, size=n_skus)
    dept_a_mask = (np.arange(n_skus) < n_skus // 2).astype(float)

    # 4 simultaneous constraints: store budget, shelf volume, cold weight, and dept-A sub-budget:
    A = np.vstack([pc, vol, wt, pc * dept_a_mask])
    res_unc = solve_constrained_newsvendor(dists, sp, pc, sh, sv)
    unc_usage = A @ res_unc.x
    b = unc_usage * np.array([0.72, 0.78, 0.85, 0.68])
    x_min = np.where(np.arange(n_skus) % 5 == 0, 2, 0)

    for r_mode in ("ceil", "round"):
        res_oda = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, quantile_rounding=r_mode, method="oda"
        )
        res_highs = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A, b=b, x_min=x_min, quantile_rounding=r_mode, method="highs"
        )
        assert res_oda.is_feasible and res_highs.is_feasible
        assert res_oda.method_used == "oda"
        assert res_oda.x.dtype == np.int64
        assert np.all(res_oda.x >= x_min)
        assert np.all(A @ res_oda.x <= b + 1e-6)
        assert res_oda.dual_lower_bound <= res_oda.expected_cost + 1e-7
        assert res_oda.dual_lower_bound <= res_highs.expected_cost + 1e-7
        assert 0.0 <= res_oda.optimality_gap < 0.01
        rel_diff = abs(res_oda.expected_cost - res_highs.expected_cost) / max(1.0, abs(res_highs.expected_cost))
        assert rel_diff < 0.005


def test_multi_constraint_kings_and_forecast_kings_standalone_and_policy():
    mu_ddlt = np.array([14.0, 8.5, 22.0, 5.0, 11.0])
    sigma_king = np.array([3.8, 2.5, 5.2, 1.9, 3.1])
    sp = np.array([24.0, 18.0, 30.0, 14.0, 21.0])
    pc = np.array([10.0, 8.0, 12.0, 6.0, 9.0])
    sh = np.array([3.0, 2.0, 5.0, 1.5, 2.5])
    sv = np.array([2.0, 1.0, 2.5, 0.5, 1.5])
    vol = np.array([1.5, 1.0, 2.2, 0.8, 1.4])
    A = np.vstack([pc, vol])
    b = np.array([480.0, 68.0])

    # 1. Continuous Gaussian ODA vs HiGHS LP (exact strong duality):
    res_cont_oda = solve_constrained_newsvendor_kings(
        mu_ddlt, sigma_king, sp, pc, sh, sv, A=A, b=b, x_min=2.0, rounding="none", method="oda"
    )
    res_cont_highs = solve_constrained_newsvendor_kings(
        mu_ddlt, sigma_king, sp, pc, sh, sv, A=A, b=b, x_min=2.0, rounding="none", method="highs"
    )
    assert res_cont_oda.is_feasible and res_cont_oda.x.dtype == np.float64
    assert res_cont_oda.optimality_gap < 1e-3
    np.testing.assert_allclose(res_cont_oda.expected_cost, res_cont_highs.expected_cost, rtol=2e-3)

    # 2. Integer & case-pack Gaussian King's ODA vs HiGHS MILP:
    res_int_oda = solve_constrained_newsvendor_kings(
        mu_ddlt, sigma_king, sp, pc, sh, sv, A=A, b=b, x_min=[4, 2, 6, 2, 2], case_pack=2, rounding="round", method="oda"
    )
    res_int_highs = solve_constrained_newsvendor_kings(
        mu_ddlt, sigma_king, sp, pc, sh, sv, A=A, b=b, x_min=[4, 2, 6, 2, 2], case_pack=2, rounding="round", method="highs"
    )
    assert res_int_oda.is_feasible and res_int_oda.x.dtype == np.int64
    assert np.all(res_int_oda.x % 2 == 0)
    assert np.all(A @ res_int_oda.x <= b + 1e-6)
    np.testing.assert_allclose(res_int_oda.expected_cost, res_int_highs.expected_cost, rtol=5e-3)

    # 3. End-to-end NewsvendorPolicy(solver="kings" | "forecast_kings") with multi-constraints & shelf_life:
    rng = np.random.default_rng(7)
    hist_rows = []
    panel_rows = []
    for item_idx, (m_i, p_i, c_i, v_i) in enumerate([(6.0, 20.0, 8.0, 1.5), (3.5, 16.0, 6.5, 1.0), (9.0, 26.0, 10.0, 2.0)]):
        sku = f"SKU_{item_idx}"
        for d in range(1, 45):
            dem = int(rng.poisson(m_i))
            hist_rows.append({"store_id": "S1", "item_id": sku, "day": d, "demand": dem})
            if d >= 41:
                panel_rows.append(
                    {
                        "store_id": "S1",
                        "item_id": sku,
                        "day": d,
                        "target_t_plus_0": dem,
                        "target_t_plus_0_mu": m_i,
                        "target_t_plus_1_mu": m_i * 1.05,
                        "target_t_plus_2_mu": m_i * 0.95,
                        "sell_price": p_i,
                        "purchase_cost": c_i,
                        "shortage_penalty": 2.5,
                        "salvage_value": 1.0,
                        "unit_volume": v_i,
                        "shelf_life_days": 4 if item_idx == 0 else 0,
                    }
                )
    hist_df = pd.DataFrame(hist_rows)
    panel_df = pd.DataFrame(panel_rows)

    for solver_name in ("kings", "forecast_kings"):
        pol = NewsvendorPolicy(
            solver=solver_name,
            budget=240.0,
            constraints={"unit_volume": 42.0},
            x_min=2,
            case_pack=2,
            shelf_life="shelf_life_days",
            holding_cost=0.1,
            window=28,
            opt_method="oda",
        )
        res_df = resolve_target_inventory(
            panel_df,
            policy=pol,
            lead_time=1,
            cycle_time=1,
            history=hist_df,
            ts_id_cols=["store_id", "item_id"],
            group_cols=["store_id", "day"],
        )
        for (_s, _d), grp in res_df.groupby(["store_id", "day"]):
            q_g = grp["target_inventory"].to_numpy()
            assert q_g.dtype == np.int64
            assert np.all(q_g >= 2)
            assert np.all(q_g % 2 == 0)
            assert float(np.sum(q_g * grp["purchase_cost"].to_numpy())) <= 240.0 + 1e-6
            assert float(np.sum(q_g * grp["unit_volume"].to_numpy())) <= 42.0 + 1e-6


def test_oda_vs_highs_milp_synthetic_economic_scenarios_no_shelf_life():
    """
    Compare pure Numba ODA (Lagrangian relaxation + coordinate 1D binary search) against
    the zero-SOS2 incremental-delta HiGHS LP/MILP across all 5 synthetic economic scenarios
    without shelf life (smooth, erratic, intermittent, and lumpy discrete demand regimes).
    """
    rng = np.random.default_rng(2026)
    n_skus = 28
    n_days = 60
    days = np.arange(1, n_days + 1)
    depts = [
        ("FOODS_1", "FOODS"),
        ("FOODS_2", "FOODS"),
        ("FOODS_3", "FOODS"),
        ("HOUSEHOLD_1", "HOUSEHOLD"),
        ("HOUSEHOLD_2", "HOUSEHOLD"),
        ("HOBBIES_1", "HOBBIES"),
        ("HOBBIES_2", "HOBBIES"),
    ]

    sales_rows, price_rows, dists, sku_order = [], [], [], []
    for i in range(n_skus):
        dept_id, cat_id = depts[i % len(depts)]
        regime = i % 4
        base_price = round(float(rng.uniform(2.0, 24.0)), 2)
        if regime == 0:
            mu = float(rng.uniform(4.0, 16.0))
            dem = rng.poisson(mu, size=n_days)
            dists.append(DiscreteDistribution.from_parametric("poisson", (2.0 * mu, 0)))
        elif regime == 1:
            r_nb = float(rng.uniform(2.0, 5.0))
            p_nb = float(rng.uniform(0.25, 0.45))
            dem = rng.negative_binomial(r_nb, p_nb, size=n_days)
            dists.append(DiscreteDistribution.from_parametric("nbinom", (2.0 * r_nb, p_nb, 0)))
        elif regime == 2:
            pi_h = float(rng.uniform(0.20, 0.45))
            lam_h = float(rng.uniform(1.5, 3.5))
            dem = rng.binomial(1, pi_h, size=n_days) * np.maximum(1, rng.poisson(lam_h, size=n_days))
            dists.append(DiscreteDistribution.from_parametric("hurdle_poisson", (min(0.92, 1.8 * pi_h), 1.6 * lam_h, 0)))
        else:
            pi_h = float(rng.uniform(0.18, 0.40))
            dem = rng.binomial(1, pi_h, size=n_days) * np.maximum(1, rng.negative_binomial(2, 0.35, size=n_days))
            dists.append(DiscreteDistribution.from_parametric("hurdle_nbinom", (min(0.90, 1.8 * pi_h), 2.5, 0.35, 0)))

        sku_id = f"{dept_id}_{i:04d}"
        sku_order.append(sku_id)
        sales_rows.append(
            pd.DataFrame(
                {
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "item_id": sku_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "day": days,
                    "demand": dem,
                }
            )
        )
        price_rows.append(pd.DataFrame({"store_id": "CA_1", "item_id": sku_id, "day": days, "sell_price": base_price}))

    suite = generate_economic_scenario_suite(
        sales_df=pd.concat(sales_rows, ignore_index=True),
        prices_df=pd.concat(price_rows, ignore_index=True),
        scenarios=ECONOMIC_SCENARIOS,
        seeds=[42],
        train_end_day=45,
        cycle_time=1,
        lead_time=1,
    )

    vol = rng.uniform(0.5, 3.0, size=n_skus)
    wt = rng.uniform(1.0, 5.0, size=n_skus)
    xmin_arr = np.where(np.arange(n_skus) % 7 == 0, 2, 0)
    packs = np.array([1, 2, 4, 6])[np.arange(n_skus) % 4]

    for scen in ECONOMIC_SCENARIOS:
        econ = suite[(scen, 42)].sku_economics_df.set_index("item_id").loc[sku_order].reset_index()
        sp = econ["sell_price_ref"].to_numpy()
        pc = econ["purchase_cost"].to_numpy()
        sh = econ["shortage_penalty"].to_numpy()
        sv = econ["salvage_value"].to_numpy()
        foods_mask = (econ["cat_id"] == "FOODS").to_numpy(dtype=float)

        x_unc = solve_constrained_newsvendor(dists, sp, pc, sh, sv).x
        A_4 = np.vstack([pc, vol, wt, pc * foods_mask])
        u_4 = A_4 @ x_unc
        b_3 = u_4[:3] * np.array([0.74, 0.78, 0.82])
        b_4 = u_4 * np.array([0.74, 0.78, 0.82, 0.68])

        # 1. Continuous LP relaxation over discrete CDFs (strong duality -> exact objective match):
        r_cont_oda = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A_4[:3], b=b_3, quantile_rounding="none", method="oda"
        )
        r_cont_hi = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A_4[:3], b=b_3, quantile_rounding="none", method="highs"
        )
        assert r_cont_oda.is_feasible and r_cont_hi.is_feasible
        np.testing.assert_allclose(r_cont_oda.expected_cost, r_cont_hi.expected_cost, rtol=1e-4)
        np.testing.assert_allclose(r_cont_oda.dual_variables, r_cont_hi.dual_variables, atol=2e-3, rtol=2e-2)

        # 2. Unit-integer multi-constraint (ceil, round, and collinear sub-budget + x_min):
        for A_c, b_c, xm_c, r_mode in [
            (A_4[:1], b_3[:1], None, "ceil"),
            (A_4[:3], b_3, None, "ceil"),
            (A_4[:3], b_3, None, "round"),
            (A_4, b_4, xmin_arr, "ceil"),
        ]:
            r_oda = solve_constrained_newsvendor(
                dists, sp, pc, sh, sv, A=A_c, b=b_c, x_min=xm_c, quantile_rounding=r_mode, method="oda"
            )
            r_hi = solve_constrained_newsvendor(
                dists, sp, pc, sh, sv, A=A_c, b=b_c, x_min=xm_c, quantile_rounding=r_mode, method="highs"
            )
            assert r_oda.is_feasible and r_hi.is_feasible
            assert r_oda.x.dtype == np.int64 and r_hi.x.dtype == np.int64
            assert np.all(A_c @ r_oda.x <= b_c + 1e-6)
            assert np.all(A_c @ r_hi.x <= b_c + 1e-6)
            if xm_c is not None:
                assert np.all(r_oda.x >= xm_c) and np.all(r_hi.x >= xm_c)
            if r_mode == "ceil":
                assert r_oda.dual_lower_bound <= min(r_oda.expected_cost, r_hi.expected_cost) + 1e-6
            rel_gap = abs(r_oda.expected_cost - r_hi.expected_cost) / max(1.0, abs(r_hi.expected_cost))
            assert rel_gap < 0.003

        # 3. Heterogeneous case-pack lattice + x_min:
        min_pack_lhs = A_4[:3] @ (np.ceil(xmin_arr / packs) * packs)
        b_pack = np.maximum(b_3, min_pack_lhs * 1.35)
        r_cp_oda = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A_4[:3], b=b_pack, x_min=xmin_arr, case_pack=packs, method="oda"
        )
        r_cp_hi = solve_constrained_newsvendor(
            dists, sp, pc, sh, sv, A=A_4[:3], b=b_pack, x_min=xmin_arr, case_pack=packs, method="highs"
        )
        assert r_cp_oda.is_feasible and r_cp_hi.is_feasible
        assert np.all(r_cp_oda.x % packs == 0) and np.all(r_cp_hi.x % packs == 0)
        assert np.all(A_4[:3] @ r_cp_oda.x <= b_pack + 1e-6)
        rel_cp_gap = abs(r_cp_oda.expected_cost - r_cp_hi.expected_cost) / max(1.0, abs(r_cp_hi.expected_cost))
        assert rel_cp_gap < 0.015


def test_oda_vs_highs_milp_synthetic_economic_scenarios_with_shelf_life():
    """
    Compare ODA vs. zero-SOS2 HiGHS LP/MILP across all 5 synthetic economic scenarios WITH
    synthetic shelf-life data (mixing exact discrete convolution shelf-life distributions,
    CLT Gaussian shelf-life distributions, and durable non-perishable SKUs).
    """
    rng = np.random.default_rng(4096)
    n_skus = 28
    n_days = 60
    days = np.arange(1, n_days + 1)
    depts = [
        ("FOODS_1", "FOODS"),
        ("FOODS_2", "FOODS"),
        ("FOODS_3", "FOODS"),
        ("HOUSEHOLD_1", "HOUSEHOLD"),
        ("HOUSEHOLD_2", "HOUSEHOLD"),
        ("HOBBIES_1", "HOBBIES"),
        ("HOBBIES_2", "HOBBIES"),
    ]

    sales_rows, price_rows, period_dists, ddlt_dists, sku_order = [], [], [], [], []
    for i in range(n_skus):
        dept_id, cat_id = depts[i % len(depts)]
        regime = i % 4
        base_price = round(float(rng.uniform(2.0, 22.0)), 2)
        if regime == 0:
            mu = float(rng.uniform(4.0, 15.0))
            dem = rng.poisson(mu, size=n_days)
            period_dists.append(DiscreteDistribution.from_parametric("poisson", (mu, 0)))
            ddlt_dists.append(DiscreteDistribution.from_parametric("poisson", (2.0 * mu, 0)))
        elif regime == 1:
            r_nb = float(rng.uniform(2.0, 4.5))
            p_nb = float(rng.uniform(0.25, 0.45))
            dem = rng.negative_binomial(r_nb, p_nb, size=n_days)
            period_dists.append(DiscreteDistribution.from_parametric("nbinom", (r_nb, p_nb, 0)))
            ddlt_dists.append(DiscreteDistribution.from_parametric("nbinom", (2.0 * r_nb, p_nb, 0)))
        elif regime == 2:
            pi_h = float(rng.uniform(0.22, 0.45))
            lam_h = float(rng.uniform(1.5, 3.2))
            dem = rng.binomial(1, pi_h, size=n_days) * np.maximum(1, rng.poisson(lam_h, size=n_days))
            period_dists.append(DiscreteDistribution.from_parametric("hurdle_poisson", (pi_h, lam_h, 0)))
            ddlt_dists.append(DiscreteDistribution.from_parametric("hurdle_poisson", (min(0.92, 1.8 * pi_h), 1.5 * lam_h, 0)))
        else:
            pi_h = float(rng.uniform(0.20, 0.40))
            dem = rng.binomial(1, pi_h, size=n_days) * np.maximum(1, rng.negative_binomial(2, 0.35, size=n_days))
            period_dists.append(DiscreteDistribution.from_parametric("hurdle_nbinom", (pi_h, 2.0, 0.35, 0)))
            ddlt_dists.append(DiscreteDistribution.from_parametric("hurdle_nbinom", (min(0.90, 1.8 * pi_h), 2.5, 0.35, 0)))

        sku_id = f"{dept_id}_{i:04d}"
        sku_order.append(sku_id)
        sales_rows.append(
            pd.DataFrame(
                {
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "item_id": sku_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "day": days,
                    "demand": dem,
                }
            )
        )
        price_rows.append(pd.DataFrame({"store_id": "CA_1", "item_id": sku_id, "day": days, "sell_price": base_price}))

    suite = generate_economic_scenario_suite(
        sales_df=pd.concat(sales_rows, ignore_index=True),
        prices_df=pd.concat(price_rows, ignore_index=True),
        scenarios=ECONOMIC_SCENARIOS,
        seeds=[42],
        train_end_day=45,
        cycle_time=1,
        lead_time=1,
        include_shelf_life=True,
    )

    vol = rng.uniform(0.5, 3.0, size=n_skus)
    wt = rng.uniform(1.0, 5.0, size=n_skus)
    xmin_arr = np.where(np.arange(n_skus) % 7 == 0, 2, 0)
    packs = np.array([1, 2, 4, 6])[np.arange(n_skus) % 4]

    for scen in ECONOMIC_SCENARIOS:
        econ = suite[(scen, 42)].sku_economics_df.set_index("item_id").loc[sku_order].reset_index()
        sp = econ["sell_price_ref"].to_numpy()
        pc = econ["purchase_cost"].to_numpy()
        sh = econ["shortage_penalty"].to_numpy()
        sv = econ["salvage_value"].to_numpy()
        hc = econ["cycle_holding_cost"].to_numpy()
        sl_p = econ["shelf_life_periods"].to_numpy()
        # Use clt_threshold=20 so FOODS_2 / HOBBIES_2 exercise CLT Gaussian shelf life alongside exact convolution:
        sl_dists = [
            build_shelf_life_distribution(d_p, int(L), clt_threshold=20) if int(L) > 0 else None
            for d_p, L in zip(period_dists, sl_p)
        ]

        foods_mask = (econ["cat_id"] == "FOODS").to_numpy(dtype=float)
        x_unc = solve_constrained_newsvendor(
            ddlt_dists, sp, pc, sh, sv, shelf_life_distributions=sl_dists, holding_cost=hc
        ).x
        A_4 = np.vstack([pc, vol, wt, pc * foods_mask])
        u_4 = A_4 @ x_unc
        b_3 = np.maximum((A_4[:3] @ xmin_arr) * 1.3 + 5.0, u_4[:3] * np.array([0.74, 0.78, 0.82]))
        b_4 = np.maximum((A_4 @ xmin_arr) * 1.3 + 5.0, u_4 * np.array([0.74, 0.78, 0.82, 0.68]))

        # 1. Continuous LP relaxation with coupled primary PMF + shelf-life CDFs:
        r_cont_oda = solve_constrained_newsvendor(
            ddlt_dists,
            sp,
            pc,
            sh,
            sv,
            shelf_life_distributions=sl_dists,
            holding_cost=hc,
            A=A_4[:3],
            b=b_3,
            quantile_rounding="none",
            method="oda",
        )
        r_cont_hi = solve_constrained_newsvendor(
            ddlt_dists,
            sp,
            pc,
            sh,
            sv,
            shelf_life_distributions=sl_dists,
            holding_cost=hc,
            A=A_4[:3],
            b=b_3,
            quantile_rounding="none",
            method="highs",
        )
        assert r_cont_oda.is_feasible and r_cont_hi.is_feasible
        np.testing.assert_allclose(r_cont_oda.expected_cost, r_cont_hi.expected_cost, rtol=5e-4)

        # 2. Unit-integer multi-constraint with shelf life (ceil, round, and collinear sub-budget + x_min):
        for A_c, b_c, xm_c, r_mode in [
            (A_4[:1], b_3[:1], None, "ceil"),
            (A_4[:3], b_3, None, "ceil"),
            (A_4[:3], b_3, None, "round"),
            (A_4, b_4, xmin_arr, "ceil"),
        ]:
            r_oda = solve_constrained_newsvendor(
                ddlt_dists,
                sp,
                pc,
                sh,
                sv,
                shelf_life_distributions=sl_dists,
                holding_cost=hc,
                A=A_c,
                b=b_c,
                x_min=xm_c,
                quantile_rounding=r_mode,
                method="oda",
            )
            r_hi = solve_constrained_newsvendor(
                ddlt_dists,
                sp,
                pc,
                sh,
                sv,
                shelf_life_distributions=sl_dists,
                holding_cost=hc,
                A=A_c,
                b=b_c,
                x_min=xm_c,
                quantile_rounding=r_mode,
                method="highs",
            )
            assert r_oda.is_feasible and r_hi.is_feasible
            assert np.all(A_c @ r_oda.x <= b_c + 1e-6)
            assert np.all(A_c @ r_hi.x <= b_c + 1e-6)
            if xm_c is not None:
                assert np.all(r_oda.x >= xm_c) and np.all(r_hi.x >= xm_c)
            if r_mode == "ceil":
                assert r_oda.dual_lower_bound <= min(r_oda.expected_cost, r_hi.expected_cost) + 1e-6
            rel_gap = abs(r_oda.expected_cost - r_hi.expected_cost) / max(1.0, abs(r_hi.expected_cost))
            assert rel_gap < 0.005

        # 3. Heterogeneous case-pack lattice + shelf life:
        min_pack_lhs = A_4[:3] @ (np.ceil(xmin_arr / packs) * packs)
        b_pack = np.maximum(b_3, min_pack_lhs * 1.35 + 5.0)
        r_cp_oda = solve_constrained_newsvendor(
            ddlt_dists,
            sp,
            pc,
            sh,
            sv,
            shelf_life_distributions=sl_dists,
            holding_cost=hc,
            A=A_4[:3],
            b=b_pack,
            x_min=xmin_arr,
            case_pack=packs,
            method="oda",
        )
        r_cp_hi = solve_constrained_newsvendor(
            ddlt_dists,
            sp,
            pc,
            sh,
            sv,
            shelf_life_distributions=sl_dists,
            holding_cost=hc,
            A=A_4[:3],
            b=b_pack,
            x_min=xmin_arr,
            case_pack=packs,
            method="highs",
        )
        assert r_cp_oda.is_feasible and r_cp_hi.is_feasible
        assert np.all(r_cp_oda.x % packs == 0) and np.all(r_cp_hi.x % packs == 0)
        rel_cp_gap = abs(r_cp_oda.expected_cost - r_cp_hi.expected_cost) / max(1.0, abs(r_cp_hi.expected_cost))
        assert rel_cp_gap < 0.015


def test_perishable_economic_mixture_equivalence_and_tail_capping():
    """
    Verify that replacing (D_i, D_i^{SL}) with the economically weighted mixture distribution
        H_i(x) = ((C_{u,i} + h_i) F_{D_i}(x) + (c_i - v_i) F_{D_i^{SL}}(x)) / (C_{u,i} + h_i + c_i - v_i)
    and solving a standard non-perishable constrained newsvendor yields the exact same optimal
    decisions x*, dual shadow prices lambda*, and constant-shifted objective.
    """
    d_periods = [
        DiscreteDistribution.from_parametric("poisson", (5.5, 0)),
        DiscreteDistribution.from_parametric("nbinom", (3.0, 0.38, 0)),
        DiscreteDistribution.from_parametric("hurdle_poisson", (0.55, 3.2, 0)),
        DiscreteDistribution.from_parametric("poisson", (8.0, 0)),
        DiscreteDistribution.from_parametric("nbinom", (4.0, 0.42, 0)),
    ]
    ddlt_dists = [dp + dp for dp in d_periods]
    sl_days = [3, 5, 4, 0, 35]  # item 3 durable (None), item 4 CLT Gaussian (L=35 >= 30), items 0..2 discrete conv
    sl_dists = [
        build_shelf_life_distribution(dp, L, clt_threshold=30) if L > 0 else None
        for dp, L in zip(d_periods, sl_days)
    ]

    sp = np.array([22.0, 17.5, 25.0, 14.0, 19.0])
    pc = np.array([9.0, 7.5, 10.0, 6.0, 8.0])
    sh = np.array([3.0, 2.0, 4.0, 1.5, 2.5])
    sv = np.array([1.0, 0.5, 1.5, 5.999994, 1.2])
    hc = np.array([0.25, 0.20, 0.30, 0.15, 0.22])
    vol = np.array([1.4, 1.8, 1.1, 2.2, 1.6])
    A = np.vstack([pc, vol])

    # 1. Pure discrete mixture subset (items 0..3) — exact algebraic equivalence across ceil, continuous, and case packs:
    idx_disc = [0, 1, 2, 3]
    unc_disc = solve_constrained_newsvendor(
        [ddlt_dists[i] for i in idx_disc],
        sp[idx_disc],
        pc[idx_disc],
        sh[idx_disc],
        sv[idx_disc],
        shelf_life_distributions=[sl_dists[i] for i in idx_disc],
        holding_cost=hc[idx_disc],
    )
    mix_disc_full = [
        build_perishable_mixture_distribution(
            ddlt_dists[i], sl_dists[i], sp[i], pc[i], sh[i], sv[i], hc[i]
        )
        for i in idx_disc
    ]
    mix_disc_capped = [
        build_perishable_mixture_distribution(
            ddlt_dists[i], sl_dists[i], sp[i], pc[i], sh[i], sv[i], hc[i], max_support=int(unc_disc.x[k]) + 2
        )
        for k, i in enumerate(idx_disc)
    ]

    b_disc = (A[:, idx_disc] @ unc_disc.x) * np.array([0.72, 0.78])
    for mix_list, check_const_shift in [(mix_disc_full, True), (mix_disc_capped, False)]:
        for r_mode, cp_val in [("ceil", None), ("none", None), ("ceil", [2, 3, 2, 4])]:
            r_perish = solve_constrained_newsvendor(
                [ddlt_dists[i] for i in idx_disc],
                sp[idx_disc],
                pc[idx_disc],
                sh[idx_disc],
                sv[idx_disc],
                shelf_life_distributions=[sl_dists[i] for i in idx_disc],
                holding_cost=hc[idx_disc],
                A=A[:, idx_disc],
                b=b_disc,
                case_pack=cp_val,
                quantile_rounding=r_mode,
                method="oda",
            )
            r_mix = solve_constrained_newsvendor(
                mix_list,
                sp[idx_disc],
                pc[idx_disc],
                sh[idx_disc],
                sv[idx_disc],
                shelf_life_distributions=None,
                holding_cost=hc[idx_disc],
                A=A[:, idx_disc],
                b=b_disc,
                case_pack=cp_val,
                quantile_rounding=r_mode,
                method="oda",
            )
            np.testing.assert_allclose(r_perish.x, r_mix.x, atol=1e-4)
            np.testing.assert_allclose(r_perish.dual_variables, r_mix.dual_variables, atol=1e-4, rtol=1e-3)
            if check_const_shift:
                cu_sub = sp[idx_disc] - pc[idx_disc] + sh[idx_disc]
                mean_shift = sum(
                    cu_sub[k] * (mix_list[k].mean() - ddlt_dists[i].mean())
                    for k, i in enumerate(idx_disc)
                )
                np.testing.assert_allclose(r_mix.expected_cost - r_perish.expected_cost, mean_shift, rtol=1e-6, atol=1e-6)

    # 2. Mixed discrete DDLT + CLT Gaussian shelf-life item (item 4):
    mix_clt = build_perishable_mixture_distribution(
        ddlt_dists[4], sl_dists[4], sp[4], pc[4], sh[4], sv[4], hc[4]
    )
    assert isinstance(mix_clt, ContinuousQuantileDistribution)
    r_p4 = solve_constrained_newsvendor(
        [ddlt_dists[4]], [sp[4]], [pc[4]], [sh[4]], [sv[4]], shelf_life_distributions=[sl_dists[4]], holding_cost=[hc[4]]
    )
    r_m4 = solve_constrained_newsvendor(
        [mix_clt], [sp[4]], [pc[4]], [sh[4]], [sv[4]], shelf_life_distributions=None, holding_cost=[hc[4]], quantile_rounding="ceil"
    )
    assert abs(float(r_p4.x[0]) - math.ceil(float(r_m4.x[0]) - 1e-6)) <= 1.0
