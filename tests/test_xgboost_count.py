"""Unit tests for XGBoostCountForecaster & XGBoostHurdleForecaster (CPU & CUDA, Poisson/NB2/Hurdle/Tweedie)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

from opti_stock import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    ForecastRepresentation,
    PackedDDLTBundle,
    RegimeRouterForecaster,
    XGBoostCountForecaster,
    XGBoostCountModel,
    XGBoostHurdleForecaster,
    compute_lead_time_demand,
    evaluate_ddlt_calibration,
    evaluate_forecast_pit,
    generate_economic_scenario,
    load_forecaster,
    populate_model_quantiles,
    simulate_inventory,
    solve_multi_product_newsvendor,
)
from opti_stock.models.xgboost_count import (
    _compute_binary_base_margin,
    _compute_positive_base_margin,
    _fit_binary_margin_calibration,
    _fit_positive_margin_calibration,
)
from opti_stock.models.xgboost_quantile import is_xgboost_cuda_available


def _make_count_panel(
    n_items: int = 6,
    n_days: int = 150,
    seed: int = 7,
) -> tuple[DiscreteTimeSeries, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_items):
        is_interm = k < 3
        pi_true = 0.22 if is_interm else 0.92
        pos_rate = 1.4 if is_interm else (3.5 + 1.5 * k)
        for d in range(1, n_days + 1):
            wknd_mult = 1.35 if d % 7 in (0, 1) else 1.0
            if rng.random() >= pi_true:
                y = 0
            else:
                r = 2.2
                mu_pos = pos_rate * wknd_mult
                y = 1 + int(rng.negative_binomial(r, r / (r + mu_pos)))
            rows.append(
                {
                    "store_id": "S1",
                    "cat_id": "FOODS" if k % 2 == 0 else "HOBBIES",
                    "dept_id": "D1",
                    "item_id": f"I{k}",
                    "day": d,
                    "demand": y,
                }
            )
    sales_df = pd.DataFrame(rows)
    cal_df = pd.DataFrame(
        {
            "day": range(1, n_days + 10),
            "wday": [((d - 1) % 7) + 1 for d in range(1, n_days + 10)],
            "event_type": ["Promo" if d % 11 == 0 else "none" for d in range(1, n_days + 10)],
        }
    )
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7, 28),
        num_future_targets=3,
        num_test_days=6,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        include_zero_freq=True,
        fit_historical_distributions=True,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(
        cal_df,
        "event_type",
        join_on=[],
        is_cat_feature=True,
        default_value="none",
        align_to_target_horizon=True,
    )
    return ts, sales_df, cal_df


def test_tree_zero_binary_and_positive_margin_calibration_balance():
    rng = np.random.default_rng(99)
    b_raw = np.concatenate([np.zeros(400), rng.exponential(scale=2.5, size=1200)])
    X_df = pd.DataFrame({"rolling_mean_28": np.log1p(b_raw).astype(np.float32)})
    w = rng.uniform(0.5, 4.0, size=len(b_raw))

    true_p = np.where(b_raw <= 0, 0.04, 1.0 - np.exp(-0.85 * b_raw))
    y_bin = (rng.random(len(b_raw)) < true_p).astype(np.float32)

    pi_z, rate_p = _fit_binary_margin_calibration(X_df, y_bin, w, "rolling_mean_28", anchor_is_log1p=True)
    bm_bin = _compute_binary_base_margin(X_df, "rolling_mean_28", True, pi_z, rate_p)
    assert bm_bin is not None and bm_bin.dtype == np.float32
    p0 = 1.0 / (1.0 + np.exp(-bm_bin.astype(np.float64)))
    zero_m = b_raw <= 1e-6
    pos_m = ~zero_m
    assert np.average(p0[zero_m], weights=w[zero_m]) == pytest.approx(
        np.average(y_bin[zero_m], weights=w[zero_m]), abs=1e-4
    )
    assert np.average(p0[pos_m], weights=w[pos_m]) == pytest.approx(
        np.average(y_bin[pos_m], weights=w[pos_m]), abs=1e-3
    )

    # Positive stage: Tree-0 conditional mean must stay strictly > 1 everywhere and match weighted average
    y_pos = 1.0 + rng.poisson(0.7 * b_raw + 0.35)
    pm_z, sc_p = _fit_positive_margin_calibration(X_df, y_pos, w, "rolling_mean_28", anchor_is_log1p=True)
    bm_pos = _compute_positive_base_margin(X_df, "rolling_mean_28", True, pm_z, sc_p)
    assert bm_pos is not None
    m0 = np.exp(bm_pos.astype(np.float64))
    assert np.all(m0 > 1.0)
    assert np.average(m0[pos_m], weights=w[pos_m]) == pytest.approx(
        np.average(y_pos[pos_m], weights=w[pos_m]), rel=1e-3
    )


@pytest.mark.parametrize(
    "distribution,hurdle,mean_objective",
    [
        ("poisson", False, "count:poisson"),
        ("nbinom", False, "count:poisson"),
        ("nbinom", False, "reg:tweedie"),
        ("poisson", True, "count:poisson"),
        ("nbinom", True, "count:poisson"),
        ("nbinom", True, "reg:tweedie"),
    ],
)
def test_xgboost_count_and_hurdle_end_to_end_cpu(tmp_path, distribution, hurdle, mean_objective):
    ts, sales_df, cal_df = _make_count_panel()
    cls = XGBoostHurdleForecaster if (hurdle and mean_objective == "reg:tweedie") else XGBoostCountForecaster
    kwargs = dict(
        distribution=distribution,
        mean_objective=mean_objective,
        num_valid_days=14,
        min_alpha_rows=35,
        xgboost_params={
            "n_estimators": 35,
            "max_depth": 4,
            "learning_rate": 0.1,
            "device": "cpu",
            "verbose_eval": False,
        },
    )
    if cls is XGBoostCountForecaster:
        kwargs["hurdle"] = hurdle

    fc = cls(**kwargs)
    model = fc.fit(ts)
    assert isinstance(model, XGBoostCountModel)
    expected_stages = {"zero", "positive"} if hurdle else {"mean"}
    assert set(model.models[()].keys()) == expected_stages
    for b in model.models[()].values():
        assert b.device == "cpu"

    fi = model.feature_importance()
    assert set(fi["stage"].unique()) == expected_stages

    preds = fc.predict(ts)
    schema = preds.attrs["forecast_schema"]
    assert schema.representation == (
        ForecastRepresentation.PARAMETRIC_HURDLE if hurdle else ForecastRepresentation.PARAMETRIC_GLM
    )

    for t in ts.target_cols:
        mu = preds[f"{t}_mu"].to_numpy()
        alpha = preds[f"{t}_alpha"].to_numpy()
        assert np.all(np.isfinite(mu)) and np.all(mu >= 0.0)
        if distribution == "poisson":
            assert np.all(alpha == 0.0)
        else:
            assert np.all(alpha > 0.0)
        if hurdle:
            pi = preds[f"{t}_pi"].to_numpy()
            lam = preds[f"{t}_lambda"].to_numpy()
            assert np.all((pi >= 0.0) & (pi <= 1.0)) and np.all(lam > 0.0)
            p0 = np.where(alpha > 0, (1.0 + alpha * lam) ** (-1.0 / np.where(alpha > 0, alpha, 1.0)), np.exp(-lam))
            np.testing.assert_allclose(mu, pi * lam / (1.0 - p0), rtol=1e-4)

    t0 = ts.target_cols[0]
    low = preds.loc[preds["item_id"].isin(["I0", "I1", "I2"]), f"{t0}_mu"].mean()
    high = preds.loc[~preds["item_id"].isin(["I0", "I1", "I2"]), f"{t0}_mu"].mean()
    assert low < high

    # Quantiles, PIT, DDLT calibration & DDLT dispatcher
    q_df = populate_model_quantiles(preds, ts.target_cols, quantiles=(0.1, 0.5, 0.9, 0.95))
    assert (q_df[f"{t0}_q0.95"] >= q_df[f"{t0}_q0.5"]).all()

    pit = evaluate_forecast_pit(preds, ts.target_cols, levels=(0.5, 0.9), quantiles=(0.1, 0.5, 0.9))
    overall = pit.summary_df[(pit.summary_df["group"] == "overall") & (pit.summary_df["target"] == "all_horizons")]
    assert np.isfinite(overall["crps"].iloc[0])

    lt = {"S1": DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)}
    ddlt_df = fc.compute_ddlt(
        ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False, return_distribution=True
    )
    assert len(ddlt_df) == len(preds)
    ddlt_cal = evaluate_ddlt_calibration(
        ddlt_df,
        sales_df,
        lead_time=lt,
        ts_id_cols=["store_id", "item_id"],
        lead_time_keys=["store_id"],
        period_col="day",
    )
    assert np.isfinite(ddlt_cal.summary_df["crps"].iloc[0])

    disp_type = "xgboost_hurdle" if cls is XGBoostHurdleForecaster else "xgboost_count"
    ddlt_disp = compute_lead_time_demand(
        ts, model, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, model_type=disp_type, pred_first_day=True
    )
    assert len(ddlt_disp) == 6 and (ddlt_disp["target_inventory"] >= 0).all()

    # Full bundle + bare container round-trip via load_forecaster + predict_from_raw
    bundle_dir = tmp_path / f"xgb_cnt_{distribution}_{hurdle}_{mean_objective.replace(':', '_')}"
    fc.save(bundle_dir)
    loaded = load_forecaster(bundle_dir)
    assert isinstance(loaded, cls)
    preds2 = loaded.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds[f"{t}_mu"], preds2[f"{t}_mu"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(preds[f"{t}_alpha"], preds2[f"{t}_alpha"], rtol=1e-6)

    bare_dir = tmp_path / f"bare_{distribution}_{hurdle}_{mean_objective.replace(':', '_')}"
    model.save(bare_dir, prefix="xgboost_hurdle" if cls is XGBoostHurdleForecaster else "xgboost_count")
    loaded_bare = load_forecaster(bare_dir)
    assert isinstance(loaded_bare, cls)

    raw_preds = loaded.predict_from_raw(
        sales_df,
        calendar_df=cal_df,
        external_features={"event_type": cal_df},
        period=150,
    )
    assert len(raw_preds) == 6 and np.isfinite(raw_preds[f"{t0}_mu"]).all()


@pytest.mark.skipif(not is_xgboost_cuda_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("hurdle", [False, True])
def test_xgboost_count_cuda_training_cross_device_reload_and_newsvendor(tmp_path, hurdle):
    ts, sales_df, _ = _make_count_panel()
    fc_gpu = XGBoostCountForecaster(
        distribution="nbinom",
        hurdle=hurdle,
        num_valid_days=14,
        min_alpha_rows=35,
        xgboost_params={
            "n_estimators": 35,
            "max_depth": 4,
            "learning_rate": 0.1,
            "device": "cuda",
            "verbose_eval": False,
        },
    )
    m_gpu = fc_gpu.fit(ts)
    for b in m_gpu.models[()].values():
        assert b.device == "cuda"

    preds_gpu = fc_gpu.predict(ts)

    # Save CUDA bundle and reload explicitly onto CPU:
    bdir = tmp_path / f"cuda_to_cpu_{hurdle}"
    fc_gpu.save(bdir)
    fc_cpu = XGBoostCountForecaster.load(bdir, device="cpu")
    assert fc_cpu.model is not None
    for b in fc_cpu.model.models[()].values():
        assert b.device == "cpu"

    preds_cpu = fc_cpu.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds_gpu[f"{t}_mu"], preds_cpu[f"{t}_mu"], rtol=1e-5, atol=1e-5)

    # End-to-end DDLT -> multi-product newsvendor -> inventory simulation
    lt = {"S1": DiscreteDistribution(np.array([0.6, 0.4]), min_value=1)}
    ddlt_dists = fc_gpu.compute_ddlt(
        ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False, return_distribution=True
    )
    n_items = ddlt_dists["item_id"].nunique()
    n_periods = len(ddlt_dists) // n_items
    packed = PackedDDLTBundle.from_distributions(
        ddlt_dists["demand_distribution"].tolist(), n_items=n_items, n_periods=n_periods
    )
    assert packed.n_days == n_periods
    n_rows = len(ddlt_dists)
    p_sell = np.full(n_rows, 5.0)
    c_buy = np.full(n_rows, 3.0)
    b_pen = np.full(n_rows, 1.0)
    v_salv = np.full(n_rows, 2.85)
    ddlt_dists = ddlt_dists.copy()
    ddlt_dists["target_inventory"] = solve_multi_product_newsvendor(
        ddlt_dists["demand_distribution"],
        selling_price=p_sell,
        purchase_cost=c_buy,
        shortage_penalty=b_pen,
        available_budget=float(n_rows * 25.0),
        salvage_value=v_salv,
        quantile_rounding="round",
    )
    sim = simulate_inventory(
        ddlt_dists,
        lead_time=lt,
        lead_time_keys=["store_id"],
        cycle_time=1,
        policy="precomputed",
        item_id_cols=["store_id", "item_id"],
        period_col="day",
        demand_col="demand",
        random_seed=42,
    )
    assert float(sim.summary_df["fill_rate"].iloc[0]) > 0.5


def test_regime_router_combining_xgboost_count_and_hurdle(tmp_path):
    ts, sales_df, _ = _make_count_panel()
    xgb_params = {"n_estimators": 25, "max_depth": 3, "device": "auto", "verbose_eval": False}
    router = RegimeRouterForecaster(
        primary_forecaster=XGBoostCountForecaster(
            distribution="nbinom", hurdle=False, num_valid_days=14, min_alpha_rows=20, xgboost_params=xgb_params
        ),
        intermittent_forecaster=XGBoostHurdleForecaster(
            distribution="nbinom", num_valid_days=14, min_alpha_rows=20, xgboost_params=xgb_params
        ),
        intermittent_regimes=("intermittent", "lumpy"),
        quantiles=(0.1, 0.5, 0.9, 0.95),
    )
    router.fit(ts, history=sales_df)
    r_preds = router.predict(ts)
    assert r_preds.attrs["forecast_schema"].is_hybrid

    lt = {"S1": DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)}
    r_ddlt = router.compute_ddlt(
        ts, df=r_preds, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False
    )
    assert len(r_ddlt) == len(r_preds) and (r_ddlt["target_inventory"] >= 0).all()

    r_dir = tmp_path / "router_xgb_cnt_hurdle"
    router.save(r_dir)
    loaded_router = load_forecaster(r_dir)
    assert isinstance(loaded_router, RegimeRouterForecaster)
    np.testing.assert_allclose(r_preds["target_t_plus_0_mu"], loaded_router.predict(ts)["target_t_plus_0_mu"], rtol=1e-5)


def test_xgboost_count_validation_degenerate_constants_and_import_isolation():
    with pytest.raises(ValueError, match="distribution"):
        XGBoostCountForecaster(distribution="gamma")
    with pytest.raises(ValueError, match="mean_objective"):
        XGBoostCountForecaster(mean_objective="reg:quantileerror")
    with pytest.raises(ValueError, match="stacked_zero_subsample_frac"):
        XGBoostCountForecaster(stacked_zero_subsample_frac=0.0)

    # All-zero group fallback in hurdle mode
    zero_rows = [
        {"store_id": "S1", "item_id": f"Z{k}", "day": d, "demand": 0}
        for k in range(2)
        for d in range(1, 45)
    ]
    ts_zero = DiscreteTimeSeries(
        pd.DataFrame(zero_rows),
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=2,
        num_test_days=4,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
    )
    h_fc = XGBoostHurdleForecaster(
        num_valid_days=5, xgboost_params={"n_estimators": 5, "device": "cpu", "verbose_eval": False}
    )
    h_fc.fit(ts_zero)
    z_preds = h_fc.predict(ts_zero)
    assert np.all(z_preds["target_t_plus_0_pi"] == 0.0)
    assert np.all(z_preds["target_t_plus_0_mu"] == 0.0)

    # Importing and using XGBoostCountForecaster does not load catboost or statsmodels
    code = (
        "import sys; "
        "from opti_stock import XGBoostCountForecaster, XGBoostHurdleForecaster; "
        "loaded = {m for m in ('catboost', 'statsmodels') if m in sys.modules}; "
        "print(sorted(loaded))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": "src"},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
