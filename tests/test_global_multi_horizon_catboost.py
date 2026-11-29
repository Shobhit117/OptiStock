"""Unit tests for the Single Global Multi-Horizon CatBoost forecaster and Legacy Per-Horizon CatBoost forecaster."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    CatBoostQuantileForecaster,
    DiscreteDistribution,
    DiscreteTimeSeries,
    LegacyPerHorizonCatBoostForecaster,
    load_forecaster,
)
from probabilistic_modeling.models.catboost_quantile import (
    GLOBAL_MODEL_KEY,
    HorizonStackSpec,
    build_stacked_horizon_frame,
)
from probabilistic_modeling.models.legacy import LegacyCatBoostQuantileForecaster


def _make_panel(num_days: int = 45, wday_base: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(101)
    sales_rows = []
    price_rows = []
    for item_id, base_rate, base_price in [("SKU_A", 5.0, 2.0), ("SKU_B", 1.5, 4.0)]:
        for d in range(1, num_days + 1):
            wday = ((d - 1) % 7) + wday_base
            is_wknd = 1.0 if (wday in ({1, 2} if wday_base == 1 else {5, 6})) else 0.0
            price = base_price - (0.5 if d % 10 == 0 else 0.0)
            sales_rows.append(
                {
                    "store_id": "CA_1",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_1",
                    "item_id": item_id,
                    "day": d,
                    "demand": int(rng.poisson(base_rate + 2.0 * is_wknd)),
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
        # Future price rows beyond num_days
        for d in range(num_days + 1, num_days + 6):
            price_rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": item_id,
                    "day": d,
                    "sell_price": base_price - (0.75 if d == num_days + 2 else 0.0),
                }
            )

    cal_rows = []
    for d in range(1, num_days + 6):
        cal_rows.append(
            {
                "day": d,
                "wday": ((d - 1) % 7) + wday_base,
                "is_event": 1 if d % 9 == 0 else 0,
                "event_type": "Sporting" if d % 9 == 0 else "no_event",
            }
        )
    return pd.DataFrame(sales_rows), pd.DataFrame(cal_rows), pd.DataFrame(price_rows)


@pytest.mark.parametrize("wday_base", [1, 0])
def test_horizon_stack_spec_collapses_aligned_families_and_shifts_rel_and_wday(wday_base: int):
    sales_df, cal_df, price_df = _make_panel(num_days=40, wday_base=wday_base)
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=4,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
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
    ts.add_feature(cal_df, "is_event", join_on=[], default_value=0, align_to_target_horizon=True)
    ts.add_feature(
        cal_df, "event_type", join_on=[], is_cat_feature=True, default_value="no_event", align_to_target_horizon=True
    )

    cat_cols = list(dict.fromkeys([*ts.categorical_feature_cols, "item_id", "dept_id", "cat_id"]))
    num_cols = [c for c in ts.feature_cols if c not in cat_cols]

    spec = HorizonStackSpec.from_time_series(ts, feature_cols=num_cols, cat_cols=cat_cols)
    assert set(spec.aligned_num_families.keys()) == {"sell_price", "is_event"}
    assert set(spec.aligned_cat_families.keys()) == {"event_type"}
    assert spec.aligned_rel_adjustments == {"sell_price_rel_7": "sell_price"}
    assert spec.wday_base == wday_base
    # None of the *_lag_minus_* columns remain in stacked feature names:
    for col in spec.stacked_num_cols + spec.stacked_cat_cols:
        assert "_lag_minus_" not in col
    assert "horizon" in spec.stacked_num_cols
    assert "horizon_mod_7" in spec.stacked_num_cols

    sample_df = ts.df.iloc[:5].reset_index(drop=True)
    idx = np.arange(len(sample_df), dtype=np.intp)
    X_st, y_st, _ = build_stacked_horizon_frame(sample_df, spec, [idx, idx, idx], include_targets=True)
    assert len(X_st) == 3 * len(sample_df)
    assert y_st is not None and len(y_st) == 3 * len(sample_df)

    m = len(sample_df)
    for h in range(3):
        block = X_st.iloc[h * m : (h + 1) * m].reset_index(drop=True)
        assert np.allclose(block["horizon"], h)
        price_col = "sell_price" if h == 0 else f"sell_price_lag_minus_{h}"
        event_col = "is_event" if h == 0 else f"is_event_lag_minus_{h}"
        etype_col = "event_type" if h == 0 else f"event_type_lag_minus_{h}"

        np.testing.assert_allclose(block["sell_price"], sample_df[price_col].to_numpy(dtype=np.float32))
        np.testing.assert_allclose(block["is_event"], sample_df[event_col].to_numpy(dtype=np.float32))
        assert list(block["event_type"].astype(str)) == list(sample_df[etype_col].astype(str))

        # Exact target-day relative price deviation: sell_price(t+h) - rolling_mean_7(t)
        expected_rel = (
            sample_df[price_col].to_numpy(dtype=np.float32)
            - sample_df["sell_price"].to_numpy(dtype=np.float32)
            + sample_df["sell_price_rel_7"].to_numpy(dtype=np.float32)
        )
        np.testing.assert_allclose(block["sell_price_rel_7"], expected_rel, atol=1e-6)

        # Exact target-day weekday shift:
        orig_wday = sample_df["wday"].astype(int).to_numpy()
        expected_wday = (((orig_wday - wday_base + h) % 7) + wday_base).astype(str)
        assert list(block["wday"].astype(str)) == list(expected_wday)


def test_global_catboost_single_model_subsampling_lead_masking_and_persistence(tmp_path):
    sales_df, cal_df, price_df = _make_panel(num_days=48, wday_base=1)
    # Add a partial future lead (lag -2 only on a 3-horizon panel) to test restrict_future_leads=True masking:
    cal_df["partial_lead"] = [10.0 if d % 4 == 0 else 0.0 for d in cal_df["day"]]

    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=4,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        fit_historical_distributions=True,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(price_df, "sell_price", join_on=["store_id", "item_id"], align_to_target_horizon=True)
    ts.add_feature(cal_df, "partial_lead", join_on=[], lags=(-2,))

    with pytest.raises(ValueError, match="horizon_subsample_frac"):
        CatBoostQuantileForecaster(horizon_subsample_frac=0.0)
    with pytest.raises(ValueError, match="horizon_subsample_frac"):
        CatBoostQuantileForecaster(horizon_subsample_frac=1.5)
    with pytest.raises(ValueError, match="stacked_zero_subsample_frac"):
        CatBoostQuantileForecaster(stacked_zero_subsample_frac=0.0)
    with pytest.raises(ValueError, match="stacked_zero_subsample_frac"):
        CatBoostQuantileForecaster(stacked_zero_subsample_frac=1.2)

    cb = CatBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        restrict_future_leads=True,
        horizon_subsample_frac=0.85,
        stacked_zero_subsample_frac=0.25,
        catboost_params={"iterations": 15, "depth": 4, "verbose": False},
    )
    model = cb.fit(ts)
    assert model.is_global_multi_horizon
    assert list(model.models[()].keys()) == [GLOBAL_MODEL_KEY]

    # Verify partial_lead_lag_minus_2 is masked to NaN for horizons h=0 and h=1 when restrict_future_leads=True:
    assert model.stack_spec is not None
    assert model.stack_spec.uncollapsed_lead_horizons.get("partial_lead_lag_minus_2") == 2
    idx2 = np.array([0, 1], dtype=np.intp)
    X_mask_check, _, _ = build_stacked_horizon_frame(ts.df.iloc[:2], model.stack_spec, [idx2, idx2, idx2])
    assert X_mask_check["partial_lead_lag_minus_2"].iloc[:4].isna().all()
    assert X_mask_check["partial_lead_lag_minus_2"].iloc[4:].notna().all()

    fi = model.feature_importance()
    assert not fi.empty
    assert (fi["target"] == "all_horizons").all()
    assert "horizon" in set(fi["feature"])

    preds = cb.predict(ts)
    for t in ts.target_cols:
        assert f"{t}_mu" in preds.columns
        assert (preds[f"{t}_q0.9"] >= preds[f"{t}_q0.5"]).all()
        assert (preds[f"{t}_q0.5"] >= preds[f"{t}_q0.1"]).all()

    bundle_dir = tmp_path / "global_cb"
    cb.save(bundle_dir)
    cbm_files = list(bundle_dir.glob("*.cbm"))
    assert len(cbm_files) == 1  # Strictly 1 .cbm file instead of H separate .cbm files

    loaded = load_forecaster(bundle_dir)
    assert isinstance(loaded, CatBoostQuantileForecaster)
    assert loaded.horizon_subsample_frac == pytest.approx(0.85)
    assert loaded.stacked_zero_subsample_frac == pytest.approx(0.25)
    preds_loaded = loaded.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds[f"{t}_mu"], preds_loaded[f"{t}_mu"])

    lt = {"CA_1": DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)}
    ddlt_first = loaded.compute_ddlt(ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1)
    assert len(ddlt_first) == 2 and (ddlt_first["target_inventory"] >= 0).all()
    ddlt_all = loaded.compute_ddlt(
        ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False
    )
    assert len(ddlt_all) == len(preds) and (ddlt_all["target_inventory"] >= 0).all()


def test_legacy_per_horizon_catboost_and_universal_loader_compat(tmp_path):
    assert LegacyCatBoostQuantileForecaster is LegacyPerHorizonCatBoostForecaster
    sales_df, cal_df, price_df = _make_panel(num_days=40, wday_base=1)
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=4,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(price_df, "sell_price", join_on=["store_id", "item_id"], align_to_target_horizon=True)

    legacy = LegacyPerHorizonCatBoostForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        catboost_params={"iterations": 12, "depth": 3, "verbose": False},
    )
    legacy_model = legacy.fit(ts)
    assert len(legacy_model.models[()]) == 3  # 3 separate per-horizon CatBoost models

    p_orig = legacy.predict(ts)

    # 1) Full forecaster bundle save/load via universal load_forecaster:
    legacy_dir = tmp_path / "legacy_bundle"
    legacy.save(legacy_dir)
    assert len(list(legacy_dir.glob("*.cbm"))) == 3
    loaded_legacy = load_forecaster(legacy_dir)
    assert isinstance(loaded_legacy, LegacyPerHorizonCatBoostForecaster)
    p_loaded = loaded_legacy.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(p_orig[f"{t}_mu"], p_loaded[f"{t}_mu"])

    # 2) Bare catboost_meta.json (without forecaster_meta.json) also dispatches to LegacyPerHorizonCatBoostForecaster:
    bare_dir = tmp_path / "bare_legacy_model"
    legacy_model.save(bare_dir)
    loaded_bare = load_forecaster(bare_dir)
    assert isinstance(loaded_bare, LegacyPerHorizonCatBoostForecaster)


def test_stacked_zero_subsample_exercises_large_panel_branch():
    rng = np.random.default_rng(77)
    rows = []
    for sku_i in range(4):
        for d in range(1, 221):
            rows.append(
                {
                    "store_id": "CA_1",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_1",
                    "item_id": f"SKU_{sku_i}",
                    "day": d,
                    "demand": int(rng.poisson(0.25 if sku_i < 2 else 3.0)),
                }
            )
    sales_df = pd.DataFrame(rows)
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=5,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        fit_historical_distributions=False,
    )
    cb = CatBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        stacked_zero_subsample_frac=0.25,
        catboost_params={"iterations": 12, "depth": 3, "verbose": False},
    )
    cb.fit(ts)
    preds = cb.predict(ts)
    assert len(preds) == 20
    assert preds["target_t_plus_0_mu"].notna().all()
    assert preds["target_t_plus_2_mu"].notna().all()


def test_global_catboost_gpu_quantile_ensemble_and_persistence(tmp_path):
    from catboost.utils import get_gpu_device_count
    from probabilistic_modeling.models.catboost_quantile import GPUQuantileEnsemble

    if get_gpu_device_count() == 0:
        pytest.skip("No CUDA GPU available for GPUQuantileEnsemble test.")

    sales_df, cal_df, price_df = _make_panel(num_days=45, wday_base=1)
    ts = DiscreteTimeSeries(
        sales_df,
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=4,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        fit_historical_distributions=False,
    )
    ts.add_calendar_features(cal_df, "wday")
    ts.add_feature(price_df, "sell_price", join_on=["store_id", "item_id"], align_to_target_horizon=True)

    cb = CatBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=5,
        catboost_params={"iterations": 15, "depth": 4, "task_type": "GPU"},
    )
    model = cb.fit(ts)
    assert isinstance(model.models[()][GLOBAL_MODEL_KEY], GPUQuantileEnsemble)

    fi = model.feature_importance()
    assert not fi.empty and "horizon" in set(fi["feature"])

    preds = cb.predict(ts)
    for t in ts.target_cols:
        assert f"{t}_mu" in preds.columns
        assert (preds[f"{t}_q0.9"] >= preds[f"{t}_q0.5"]).all()
        assert (preds[f"{t}_q0.5"] >= preds[f"{t}_q0.1"]).all()

    gpu_dir = tmp_path / "gpu_cb"
    cb.save(gpu_dir)
    assert len(list(gpu_dir.glob("*.cbm"))) == 3

    loaded = load_forecaster(gpu_dir)
    assert isinstance(loaded, CatBoostQuantileForecaster)
    preds_loaded = loaded.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds[f"{t}_mu"], preds_loaded[f"{t}_mu"])

    lt = {"CA_1": DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)}
    ddlt_all = loaded.compute_ddlt(
        ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False
    )
    assert len(ddlt_all) == len(preds) and (ddlt_all["target_inventory"] >= 0).all()


