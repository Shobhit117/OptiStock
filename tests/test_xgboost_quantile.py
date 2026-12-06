"""Unit tests for the GPU/CPU Global Multi-Horizon XGBoost quantile forecaster (`XGBoostQuantileForecaster`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    EmpiricalQuantileForecaster,
    RegimeRouterForecaster,
    XGBoostQuantileForecaster,
    XGBoostQuantileModel,
    compute_forecast_kings_target_inventory,
    compute_lead_time_demand,
    load_forecaster,
    simulate_inventory,
)
from probabilistic_modeling.models.catboost_quantile import GLOBAL_MODEL_KEY
from probabilistic_modeling.models.xgboost_quantile import (
    is_xgboost_cuda_available,
    prepare_xgboost_features,
    resolve_xgboost_device,
)


def _make_panel(num_days: int = 48) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    sales_rows = []
    price_rows = []
    skus = [
        ("SKU_FAST", "FOODS", "FOODS_1", 6.0, 2.5),
        ("SKU_MED", "HOBBIES", "HOBBIES_1", 1.8, 5.0),
        ("SKU_SLOW", "HOUSEHOLD", "HOUSEHOLD_1", 0.3, 8.0),
    ]
    for item_id, cat_id, dept_id, base_rate, base_price in skus:
        for d in range(1, num_days + 1):
            wday = ((d - 1) % 7) + 1
            is_wknd = 1.0 if wday in {1, 2} else 0.0
            price = base_price - (0.5 if d % 10 == 0 else 0.0)
            sales_rows.append(
                {
                    "store_id": "CA_1",
                    "cat_id": cat_id,
                    "dept_id": dept_id,
                    "item_id": item_id,
                    "day": d,
                    "demand": int(rng.poisson(base_rate + 1.5 * is_wknd)),
                }
            )
            price_rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": item_id,
                    "day": d,
                    "sell_price": price,
                }
            )
        for d in range(num_days + 1, num_days + 6):
            price_rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": item_id,
                    "day": d,
                    "sell_price": base_price - (0.75 if d == num_days + 2 else 0.0),
                }
            )

    cal_rows = [
        {
            "day": d,
            "wday": ((d - 1) % 7) + 1,
            "is_event": 1 if d % 9 == 0 else 0,
            "event_type": "Sporting" if d % 9 == 0 else "no_event",
            "partial_lead": 10.0 if d % 4 == 0 else 0.0,
        }
        for d in range(1, num_days + 6)
    ]
    return pd.DataFrame(sales_rows), pd.DataFrame(cal_rows), pd.DataFrame(price_rows)


def _build_ts(
    sales_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    price_df: pd.DataFrame,
    horizon: int = 3,
    num_test_days: int = 4,
) -> DiscreteTimeSeries:
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=horizon,
        num_test_days=num_test_days,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        fit_historical_distributions=True,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(
        price_df,
        "sell_price",
        join_on=["store_id", "item_id"],
        default_value=0.0,
        relative_rolling_windows=(7,),
        align_to_target_horizon=True,
    )
    ts.add_feature(
        cal_df, "event_type", join_on=[], is_cat_feature=True, default_value="no_event", align_to_target_horizon=True
    )
    ts.add_feature(cal_df, "partial_lead", join_on=[], lags=(-2,))
    return ts


def test_xgboost_validation_and_unseen_categorical_alignment():
    with pytest.raises(ValueError, match="horizon_subsample_frac"):
        XGBoostQuantileForecaster(horizon_subsample_frac=0.0)
    with pytest.raises(ValueError, match="stacked_zero_subsample_frac"):
        XGBoostQuantileForecaster(stacked_zero_subsample_frac=1.5)
    with pytest.raises(ValueError, match="target_transform"):
        XGBoostQuantileForecaster(target_transform="invalid")

    assert resolve_xgboost_device("cpu") == "cpu"
    assert resolve_xgboost_device("gpu") == "cuda"

    df_train = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "item_id": pd.Categorical(["A", "B", "A"], categories=["A", "B"]),
        }
    )
    X_tr, vocab = prepare_xgboost_features(df_train, ["x"], ["item_id"])
    assert vocab == {"item_id": ["A", "B"]}
    assert list(X_tr["item_id"].cat.codes) == [0, 1, 0]

    # Unseen category 'NEW_SKU' and missing entry map cleanly to code -1 without deprecation warnings:
    df_test = pd.DataFrame(
        {
            "x": [4.0, 5.0, 6.0],
            "item_id": ["B", "NEW_SKU", None],
        }
    )
    X_te, _ = prepare_xgboost_features(df_test, ["x"], ["item_id"], cat_categories=vocab)
    assert list(X_te["item_id"].cat.codes) == [1, -1, -1]


@pytest.mark.parametrize("multi_strategy", ["multi_output_tree", "one_output_per_tree"])
def test_global_xgboost_multi_quantile_persistence_ddlt_and_simulation(tmp_path, multi_strategy: str):
    pytest.importorskip("xgboost")
    sales_df, cal_df, price_df = _make_panel(num_days=48)
    ts = _build_ts(sales_df, cal_df, price_df, horizon=3, num_test_days=4)

    device = "cuda" if is_xgboost_cuda_available() else "cpu"
    xgb_fc = XGBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9, 0.95),
        num_valid_days=5,
        restrict_future_leads=True,
        horizon_subsample_frac=0.9,
        stacked_zero_subsample_frac=0.5,
        xgboost_params={
            "n_estimators": 25,
            "max_depth": 4,
            "learning_rate": 0.1,
            "device": device,
            "multi_strategy": multi_strategy,
            "early_stopping_rounds": 8,
            "verbose_eval": False,
        },
    )
    model = xgb_fc.fit(ts)
    assert isinstance(model, XGBoostQuantileModel)
    assert model.is_global_multi_horizon
    assert list(model.models[()].keys()) == [GLOBAL_MODEL_KEY]

    fi = model.feature_importance()
    assert not fi.empty
    assert (fi["target"] == "all_horizons").all()
    assert "horizon" in set(fi["feature"])

    preds = xgb_fc.predict(ts)
    for t in ts.target_cols:
        assert f"{t}_mu" in preds.columns
        assert (preds[f"{t}_q0.1"] >= 0.0).all()
        assert (preds[f"{t}_q0.5"] >= preds[f"{t}_q0.1"]).all()
        assert (preds[f"{t}_q0.9"] >= preds[f"{t}_q0.5"]).all()
        assert (preds[f"{t}_q0.95"] >= preds[f"{t}_q0.9"]).all()

    # Save full forecaster bundle & reload via universal load_forecaster:
    bundle_dir = tmp_path / f"xgb_{multi_strategy}"
    xgb_fc.save(bundle_dir)
    ubj_files = list(bundle_dir.glob("*.ubj"))
    assert len(ubj_files) == 1

    loaded = load_forecaster(bundle_dir)
    assert isinstance(loaded, XGBoostQuantileForecaster)
    preds_loaded = loaded.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds[f"{t}_mu"], preds_loaded[f"{t}_mu"], rtol=1e-5, atol=1e-5)

    # Bare XGBoostQuantileModel directory also loads via load_forecaster:
    bare_dir = tmp_path / f"bare_{multi_strategy}"
    model.save(bare_dir)
    loaded_bare = load_forecaster(bare_dir)
    assert isinstance(loaded_bare, XGBoostQuantileForecaster)

    # Raw inference replay (`predict_from_raw`):
    raw_preds = loaded.predict_from_raw(
        sales_df,
        calendar_df=cal_df,
        external_features={"sell_price": price_df, "event_type": cal_df, "partial_lead": cal_df},
        period=48,
    )
    assert len(raw_preds) == 3
    assert np.isfinite(raw_preds["target_t_plus_2_mu"]).all()

    # DDLT propagation & functional dispatcher `compute_lead_time_demand(..., model_type="xgboost")`:
    lt = {"CA_1": DiscreteDistribution(np.array([0.6, 0.4]), min_value=1)}
    ddlt_all = loaded.compute_ddlt(
        ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False, return_distribution=True
    )
    assert len(ddlt_all) == len(preds)

    ddlt_disp = compute_lead_time_demand(
        ts, model, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, model_type="xgboost", pred_first_day=True
    )
    assert len(ddlt_disp) == 3 and (ddlt_disp["target_inventory"] >= 0).all()

    # Hybrid Forecast + King's SS & multi-period simulation compatibility:
    fk_df = compute_forecast_kings_target_inventory(
        preds,
        lead_time=lt,
        lead_time_keys=["store_id"],
        cycle_time=1,
        service_level=0.95,
        history=sales_df,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        var_col="demand",
        window=28,
        rounding="round",
    )
    sim_res = simulate_inventory(
        fk_df,
        lead_time=lt,
        lead_time_keys=["store_id"],
        cycle_time=1,
        policy="precomputed",
        random_seed=42,
    )
    assert 0.0 <= float(sim_res.summary_df["fill_rate"].iloc[0]) <= 1.0


def test_xgboost_cpu_and_regime_router_integration(tmp_path):
    pytest.importorskip("xgboost")
    sales_df, cal_df, price_df = _make_panel(num_days=45)
    ts = _build_ts(sales_df, cal_df, price_df, horizon=3, num_test_days=3)

    # Convenience methods on DiscreteTimeSeries with explicit CPU execution:
    xgb_model = ts.train_xgboost(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        xgboost_params={"n_estimators": 15, "max_depth": 3, "device": "cpu", "verbose_eval": False},
    )
    preds_cpu = ts.predict_xgboost(xgb_model)
    assert len(preds_cpu) == 9 and np.isfinite(preds_cpu["target_t_plus_0_mu"]).all()

    # Raw-scale (`target_transform="none"`, `anchor_col=None`) mode also works end-to-end:
    raw_fc = XGBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        target_transform="none",
        anchor_col=None,
        xgboost_params={"n_estimators": 10, "max_depth": 3, "device": "cpu", "verbose_eval": False},
    )
    raw_fc.fit(ts)
    preds_raw_mode = raw_fc.predict(ts)
    assert len(preds_raw_mode) == 9 and np.isfinite(preds_raw_mode["target_t_plus_1_mu"]).all()

    # RegimeRouterForecaster with XGBoostQuantileForecaster as primary model:
    router = RegimeRouterForecaster(
        primary_forecaster=XGBoostQuantileForecaster(
            quantiles=(0.1, 0.5, 0.9),
            num_valid_days=5,
            xgboost_params={"n_estimators": 15, "max_depth": 3, "device": "cpu", "verbose_eval": False},
        ),
        intermittent_forecaster=EmpiricalQuantileForecaster(quantiles=(0.1, 0.5, 0.9), window=28, horizon=3),
        intermittent_regimes=("intermittent",),
        quantiles=(0.1, 0.5, 0.9),
    )
    router.fit(ts, history=sales_df)
    r_preds = router.predict(ts)
    assert len(r_preds) == 9 and np.isfinite(r_preds["target_t_plus_2_mu"]).all()

    router_dir = tmp_path / "router_xgb"
    router.save(router_dir)
    loaded_router = load_forecaster(router_dir)
    assert isinstance(loaded_router, RegimeRouterForecaster)
    assert isinstance(loaded_router.primary_forecaster, XGBoostQuantileForecaster)
