"""
Tests for multi-frequency generalization (`TimeGranularity`, sub-daily & super-daily panels,
daily-vs-period feature block decoupling, `IntradayFeatureBlock`, mid-day leakage invariance,
horizon stacking, seasonal baselines, SBC daily aggregation, and hourly DDLT + simulation).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    AnnualLagBlock,
    CalendarDimension,
    CalendarFeatureBlock,
    CatBoostQuantileForecaster,
    DemandStatsBlock,
    DiscreteDistribution,
    DiscreteTimeSeries,
    EmpiricalQuantileForecaster,
    EventCalendar,
    EventLiftBlock,
    GLMForecaster,
    GregorianCalendar,
    HierarchyBlock,
    HinduCalendar,
    IntradayFeatureBlock,
    PanelSection,
    TimeGranularity,
    TimeSeriesFeatureSpec,
    build_panel_sections,
    classify_demand_regimes,
    compute_lead_time_demand,
    evaluate_ddlt_calibration,
    generate_economic_scenario,
    load_forecaster,
    parse_time_granularity,
    simulate_inventory,
)
from probabilistic_modeling.features import feature_block_from_config
from probabilistic_modeling.models.catboost_quantile import HorizonStackSpec, build_stacked_horizon_frame


# ---------------------------------------------------------------------------
# 1. TimeGranularity parsing & period-grid completion
# ---------------------------------------------------------------------------


def test_parse_time_granularity_variants():
    d = parse_time_granularity("D")
    assert d == parse_time_granularity(None) == parse_time_granularity("daily") == parse_time_granularity("1D")
    assert d.is_daily and not d.is_subdaily and not d.is_superdaily and not d.is_step
    assert d.periods_per_day == 1.0 and d.step_seconds == 86400
    assert d.seasonal_periods == (7,) and d.primary_seasonal_period == 7

    h = parse_time_granularity("h")
    assert h == parse_time_granularity("1H") == parse_time_granularity("hourly")
    assert h.is_subdaily and h.steps_per_day_int == 24 and h.step_seconds == 3600
    assert h.seasonal_periods == (24, 168) and h.primary_seasonal_period == 168

    m30 = parse_time_granularity("30min")
    assert m30 == parse_time_granularity("30T")
    assert m30.is_subdaily and m30.steps_per_day_int == 48 and m30.seasonal_periods == (48, 336)

    w = parse_time_granularity("W")
    assert w.is_superdaily and pytest.approx(w.periods_per_day) == 1.0 / 7.0
    assert w.seasonal_periods == (52,) and w.primary_seasonal_period == 52

    ms = parse_time_granularity("MS")
    assert ms.is_superdaily and ms.step_seconds is None and ms.primary_seasonal_period == 12

    st = parse_time_granularity("step")
    assert st.is_step and st.seasonal_periods == () and st.primary_seasonal_period == 1

    with pytest.raises(ValueError, match="divide a 24-hour day"):
        parse_time_granularity("7h")
    with pytest.raises(ValueError):
        parse_time_granularity("not_a_freq")


def test_hourly_panel_fills_quiet_overnight_gaps():
    """If 02:00 and 03:00 have zero transactions across all SKUs, lag_24 must still mean 24 wall-clock hours."""
    full_ts = pd.date_range("2024-01-01 00:00", periods=72, freq="h")
    rows = []
    for t in full_ts:
        if t.hour in (2, 3):
            continue  # nobody sold anything at 2 AM or 3 AM
        rows.append({"item_id": "sku_1", "ts": t, "demand": 10 if t.hour == 12 else 1})
    df = pd.DataFrame(rows)

    ts = DiscreteTimeSeries(
        df,
        ts_id_cols=["item_id"],
        period_col="ts",
        var_col="demand",
        lags=(1, 24),
        rolling_windows=(24,),
        num_future_targets=4,
        num_test_periods=6,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="h",
    )
    assert ts.num_periods == 72
    # At 2024-01-02 12:00, lag_24 must be log1p(10) from 2024-01-01 12:00 (not shifted by missing 2h/3h):
    noon_day2 = ts.df[ts.df["ts"] == pd.Timestamp("2024-01-02 12:00")].iloc[0]
    assert noon_day2["lag_24"] == pytest.approx(np.log1p(10.0))
    # And the filled 02:00 row has realized demand 0:
    am2 = ts.raw_df[ts.raw_df["ts"] == pd.Timestamp("2024-01-02 02:00")].iloc[0]
    assert am2["demand"] == 0


# ---------------------------------------------------------------------------
# 2. Daily default ("D") parity / zero-regression check
# ---------------------------------------------------------------------------


def test_daily_default_config_and_stack_spec_unchanged():
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    df = pd.DataFrame(
        {
            "item_id": ["a"] * 40 + ["b"] * 40,
            "day": list(range(1, 41)) * 2,
            "demand": ([2, 3, 1, 4] * 10) + ([0, 1, 0, 2] * 10),
        }
    )
    cal = pd.DataFrame({"day": range(1, 50), "date": pd.date_range("2024-01-01", periods=49, freq="D"), "wday": [(d % 7) + 1 for d in range(49)]})
    ts = DiscreteTimeSeries(
        df,
        ["item_id"],
        "day",
        "demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_days=5,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
    )
    ts.add_calendar_features(cal, day_of_week_col="wday", use_day_of_week_features=True)
    dim = CalendarDimension([GregorianCalendar()], anchors=("weekday",))
    ts.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend"]), calendar_df=cal)

    spec_dict = ts.feature_spec.to_dict()
    assert "freq" not in spec_dict  # default "D" omits extra key for backward compatibility
    assert set(spec_dict["block_specs"][0]["period_mapping"].keys()) == {"is_datetime", "origin_period", "origin_date"}

    stack = HorizonStackSpec.from_time_series(ts, ts.feature_cols, ts.categorical_feature_cols)
    assert "horizon_mod_7" in stack.stacked_num_cols
    assert "freq" not in stack.to_dict()


# ---------------------------------------------------------------------------
# 3. Sub-daily feature blocks: daily festival/Hindu context + IntradayFeatureBlock + mid-day leakage
# ---------------------------------------------------------------------------


def _subdaily_festival_panel(freq: str = "6h", start: str = "2022-09-01", end: str = "2024-11-15"):
    """Multi-year sub-daily panel spanning 3 Diwalis (2022, 2023, 2024) with strong diurnal & festival effects."""
    hin = HinduCalendar(festival_names=["diwali"])
    ev = EventCalendar(hindu_festivals=hin, pre_window=3, post_window=2, track_events=["diwali"])
    dim = CalendarDimension([GregorianCalendar(), hin, ev], anchors=("weekday", "hindu", "festival"))

    ticks = pd.date_range(start, end, freq=freq)
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    ev_daily = ev.build(days).set_index("date")
    day_of_tick = ticks.normalize()
    is_ev = ev_daily.loc[day_of_tick, "is_event_day"].to_numpy()
    is_pre = ev_daily.loc[day_of_tick, "is_pre_event_window"].to_numpy()
    hours = ticks.hour.to_numpy()
    # Daytime peak around 12:00-18:00, quiet at 00:00:
    diurnal = np.where(hours == 0, 0.1, np.where(hours < 12, 0.8, 1.8))

    rng = np.random.default_rng(123)
    frames = []
    for item_id, cat_id, base, lift in [("sku_fest", "sweets", 3.0, 5.0), ("sku_flat", "staples", 4.0, 1.0)]:
        lam = base * diurnal * np.where(is_ev == 1, lift, np.where(is_pre == 1, 0.5 * (1.0 + lift), 1.0))
        frames.append(
            pd.DataFrame(
                {
                    "item_id": item_id,
                    "cat_id": cat_id,
                    "ts": ticks,
                    "demand": rng.poisson(lam),
                }
            )
        )
    return pd.concat(frames, ignore_index=True), dim


def test_subdaily_daily_and_intraday_blocks_alignment_and_replay(tmp_path):
    sales, dim = _subdaily_festival_panel(freq="6h")
    ts = DiscreteTimeSeries(
        sales,
        ["item_id", "cat_id"],
        "ts",
        "demand",
        lags=(1, 4, 28),
        rolling_windows=(4, 28),
        num_future_targets=6,  # 36 hours ahead -> crosses up to 2 midnight boundaries
        num_test_periods=16,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="6h",
    )
    ts.add_feature_block(CalendarFeatureBlock(dim, columns=["day_of_week", "tithi", "event_name", "days_to_diwali"]))
    ts.add_feature_block(AnnualLagBlock(dim, windows=(7,), stats=("lag", "normal_mean"), context=("available", "is_event", "event_new")))
    ts.add_feature_block(EventLiftBlock(dim, hierarchy_col="cat_id"))
    ts.add_feature_block(DemandStatsBlock(windows=(4, 28), stats=("ewm", "nonzero_mean")))
    ts.add_feature_block(HierarchyBlock(level_cols=["cat_id"], windows=(4, 28)))
    ts.add_feature_block(IntradayFeatureBlock(active_hours=(6, 22), same_slot_windows=(7,), same_weekslot_weeks=(4,)))

    # 1. Midnight-crossing horizon alignment:
    # Origin 2024-10-30 18:00 -> h=0 is Oct 30 (pre-Diwali), h=1 is 2024-10-31 00:00 (Diwali day!)
    df_f = ts.df[ts.df["item_id"] == "sku_fest"].set_index("ts")
    t_orig = pd.Timestamp("2024-10-30 18:00")
    t_diwali_00 = pd.Timestamp("2024-10-31 00:00")
    assert df_f.at[t_orig, "event_name"] != "diwali"
    assert df_f.at[t_orig, "event_name_lag_minus_1"] == "diwali"
    assert df_f.at[t_diwali_00, "event_name"] == "diwali"
    assert df_f.at[t_diwali_00, "hist_event_lift"] > 0.5
    assert df_f.at[t_diwali_00, "festival_y1_is_event"] == 1

    # Exact horizon shift invariant across both daily and intraday features:
    for h in (1, 3, 5):
        t_target = t_orig + pd.Timedelta(hours=6 * h)
        for base_col in ("tithi", "days_to_diwali", "hist_event_lift", "lag_festival_y1", "tod_sin_1", "is_active_hour"):
            assert df_f.at[t_orig, f"{base_col}_lag_minus_{h}"] == pytest.approx(df_f.at[t_target, base_col])
        assert df_f.at[t_orig, f"hour_of_day_lag_minus_{h}"] == df_f.at[t_target, "hour_of_day"]

    # 2. Config round-trip & full spec replay:
    for cfg in ts.feature_spec.block_specs:
        assert feature_block_from_config(cfg).to_config() == cfg

    spec_rt = TimeSeriesFeatureSpec.from_dict(json.loads(json.dumps(ts.feature_spec.to_dict())))
    assert spec_rt.freq == "6h"
    replayed = spec_rt.transform(sales, series_metadata=ts.series_metadata, period="all", num_test_periods=16)
    keys = ["item_id", "cat_id", "ts"]
    merged = ts.df[keys + ts.feature_cols].merge(replayed[keys + ts.feature_cols], on=keys, suffixes=("", "_r"))
    assert len(merged) == len(ts.df)
    for col in ts.feature_cols:
        np.testing.assert_allclose(merged[col].to_numpy(float), merged[f"{col}_r"].to_numpy(float), err_msg=col)

    # 3. Fit CatBoost, save bundle, load_forecaster, predict_from_raw:
    cb = CatBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_days=16,
        catboost_params={"iterations": 15, "depth": 4, "verbose": False},
    )
    cb.fit(ts)
    assert "horizon_mod_4" in cb.model.stack_spec.stacked_num_cols
    assert "horizon_mod_28" in cb.model.stack_spec.stacked_num_cols
    assert "slot_mean_7d" in cb.model.stack_spec.aligned_num_families
    assert "hist_event_lift" in cb.model.stack_spec.aligned_num_families

    cb.save(tmp_path / "cb_6h")
    loaded = load_forecaster(tmp_path / "cb_6h")
    raw_preds = loaded.predict_from_raw(sales)
    assert len(raw_preds) == 2 and np.isfinite(raw_preds["target_t_plus_5_mu"]).all()


def test_hourly_midday_leakage_invariance():
    """
    Perturbing demand at >= 14:00 on origin day D (including 14:00..23:00 of that SAME calendar day)
    must not alter ANY feature (daily or intraday) on the 14:00 origin row.
    """
    ticks = pd.date_range("2023-10-01 00:00", "2024-11-05 23:00", freq="h")
    rng = np.random.default_rng(7)
    events_df = pd.DataFrame(
        {
            "date": ["2023-10-20", "2024-10-31"],
            "event_name": ["promo_fest", "promo_fest"],
            "duration_days": [2, 2],
        }
    )
    dim = CalendarDimension(
        [GregorianCalendar(), EventCalendar(events=events_df, pre_window=2, post_window=1)],
        anchors=("weekday", "festival"),
    )
    sales = pd.DataFrame(
        {
            "item_id": np.repeat(["sku_a", "sku_b"], len(ticks)),
            "cat_id": "cat_1",
            "ts": np.tile(ticks, 2),
            "demand": rng.poisson(2.0, size=2 * len(ticks)),
        }
    )

    def _build(df_in: pd.DataFrame) -> DiscreteTimeSeries:
        ts_obj = DiscreteTimeSeries(
            df_in,
            ["item_id", "cat_id"],
            "ts",
            "demand",
            lags=(1, 24, 168),
            rolling_windows=(24, 168),
            num_future_targets=12,
            num_test_periods=0,
            use_one_hot_encoding=True,
            downsample_zeros_frac=None,
            fit_historical_distributions=False,
            freq="h",
        )
        ts_obj.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend", "is_event_day", "event_name"]))
        ts_obj.add_feature_block(AnnualLagBlock(dim, windows=(3,), stats=("lag", "normal_mean")))
        ts_obj.add_feature_block(EventLiftBlock(dim, hierarchy_col="cat_id", baseline_days=14))
        ts_obj.add_feature_block(DemandStatsBlock(windows=(24,), stats=("ewm", "max", "nonzero_mean")))
        ts_obj.add_feature_block(HierarchyBlock(level_cols=["cat_id"], windows=(24,)))
        ts_obj.add_feature_block(IntradayFeatureBlock(same_slot_windows=(7,), same_weekslot_weeks=(2,)))
        return ts_obj

    origin_ts = pd.Timestamp("2024-10-31 14:00")
    base_ts = _build(sales)

    pert_sales = sales.copy()
    pert_sales.loc[pert_sales["ts"] >= origin_ts, "demand"] += 500
    alt_ts = _build(pert_sales)

    cols = base_ts.feature_cols
    a = base_ts.df[base_ts.df["ts"] == origin_ts].sort_values("item_id")[cols].to_numpy(dtype=float)
    b = alt_ts.df[alt_ts.df["ts"] == origin_ts].sort_values("item_id")[cols].to_numpy(dtype=float)
    assert a.shape[0] == 2 and a.shape[1] > 40
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=0.0)


def test_thirty_minute_intraday_minute_column_and_integer_hour_mapping():
    # 1. 30-minute panel includes minute_of_hour & slot_mean:
    ticks_30m = pd.date_range("2024-03-01 00:00", periods=48 * 10, freq="30min")
    df_30m = pd.DataFrame({"item_id": "x", "ts": ticks_30m, "demand": (ticks_30m.minute == 30).astype(int) * 4})
    ts_30m = DiscreteTimeSeries(
        df_30m,
        ["item_id"],
        "ts",
        "demand",
        lags=(1, 48),
        rolling_windows=(48,),
        num_future_targets=3,
        num_test_periods=4,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="30min",
    )
    created = ts_30m.add_feature_block(IntradayFeatureBlock(include_slot=True, same_slot_windows=(5,), same_weekslot_weeks=()))
    assert "minute_of_hour" in created and "minute_of_hour_lag_minus_1" in created
    r_half = ts_30m.df[ts_30m.df["ts"] == pd.Timestamp("2024-03-08 10:30")].iloc[0]
    assert r_half["minute_of_hour"] == pytest.approx(30.0)
    assert r_half["minute_of_hour_lag_minus_1"] == pytest.approx(0.0)
    assert r_half["slot_mean_5d"] == pytest.approx(np.log1p(4.0))
    assert r_half["slot_mean_5d_lag_minus_1"] == pytest.approx(0.0)

    # 2. Integer hour_id mapped via calendar_df:
    n_h = 24 * 12
    cal_h = pd.DataFrame({"hour_id": np.arange(n_h), "timestamp": pd.date_range("2024-05-01 00:00", periods=n_h, freq="h")})
    sales_h = pd.DataFrame({"item_id": "x", "hour_id": np.arange(n_h), "demand": (np.arange(n_h) % 24 == 9).astype(int) * 6})
    ts_int_h = DiscreteTimeSeries(
        sales_h,
        ["item_id"],
        "hour_id",
        "demand",
        lags=(1, 24),
        rolling_windows=(24,),
        num_future_targets=4,
        num_test_periods=6,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="h",
    )
    dim = CalendarDimension([GregorianCalendar()], anchors=())
    ts_int_h.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend"]), calendar_df=cal_h, date_col="timestamp" if False else "date") if False else None
    ts_int_h.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend"], date_col="timestamp"), calendar_df=cal_h)
    ts_int_h.add_feature_block(IntradayFeatureBlock(date_col="timestamp", same_slot_windows=(5,), same_weekslot_weeks=()), calendar_df=cal_h)
    # Replay without calendar_df (learned linear timestamp mapping):
    inf_df = ts_int_h.transform(sales_h, calendar_df=None)
    assert len(inf_df) == 1 and np.isfinite(inf_df["slot_mean_5d"].iloc[0])


# ---------------------------------------------------------------------------
# 4. Super-daily ("W") weekly panel with daily festival/event blocks
# ---------------------------------------------------------------------------


def test_weekly_panel_aggregates_daily_festival_features_leak_free():
    weeks = pd.date_range("2021-01-04", "2024-11-25", freq="W-MON")
    hin = HinduCalendar(festival_names=["diwali"])
    ev = EventCalendar(hindu_festivals=hin, pre_window=3, post_window=2, track_events=["diwali"])
    dim = CalendarDimension([GregorianCalendar(), hin, ev], anchors=("weekday", "festival"))

    # Inject a strong spike on whichever week contains Diwali:
    fest_df = hin.festival_events("2021-01-01", "2024-12-31")
    diwali_dates = pd.to_datetime(fest_df.loc[fest_df["event_name"] == "diwali", "date"]).tolist()
    dem = np.full(len(weeks), 70, dtype=int)
    for w_i, w_start in enumerate(weeks):
        w_end = w_start + pd.Timedelta(days=7)
        if any(w_start <= d < w_end for d in diwali_dates):
            dem[w_i] = 700

    sales_w = pd.DataFrame({"item_id": "fest_sku", "cat_id": "gifts", "week": weeks, "demand": dem})
    ts_w = DiscreteTimeSeries(
        sales_w,
        ["item_id", "cat_id"],
        "week",
        "demand",
        lags=(1, 52),
        rolling_windows=(4, 13),
        num_future_targets=3,
        num_test_periods=6,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="W",
    )
    ts_w.add_feature_block(CalendarFeatureBlock(dim, columns=["is_event_day", "event_name", "days_to_diwali"]))
    ts_w.add_feature_block(AnnualLagBlock(dim, windows=(7,), stats=("lag",), context=("is_event",)))
    ts_w.add_feature_block(EventLiftBlock(dim, hierarchy_col="cat_id", baseline_days=28))

    # Diwali 2024 is Thu 2024-10-31 -> falls in week starting Mon 2024-10-28:
    diwali_week_2024 = pd.Timestamp("2024-10-28")
    row = ts_w.df[ts_w.df["week"] == diwali_week_2024].iloc[0]
    assert row["is_event_day"] == pytest.approx(1.0)
    assert row["event_name"] == "diwali"
    assert row["days_to_diwali"] == pytest.approx(0.0)
    assert row["hist_event_lift"] > 0.5
    assert row["festival_y1_is_event"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. SBC daily aggregation, stacked wday midnight shift, seasonal baselines & hourly simulation
# ---------------------------------------------------------------------------


def test_sbc_regime_aggregates_subdaily_so_daytime_seller_stays_smooth():
    """A SKU selling every day from 09:00..20:00 (and 0 overnight) is Smooth daily, not Intermittent."""
    ticks = pd.date_range("2024-01-01 00:00", periods=24 * 30, freq="h")
    is_daytime = (ticks.hour >= 9) & (ticks.hour < 15)  # 6 active hours/day, 18 zero hours/day
    df = pd.DataFrame({"item_id": "daytime_smooth", "ts": ticks, "demand": np.where(is_daytime, 3, 0)})

    # Naive period-level ADI would be 720 / 180 = 4.0 >= 1.32 ("intermittent"),
    # whereas freq="h" aggregates to daily (30/30 active days -> ADI = 1.0, CV^2 = 0.0 -> "smooth"):
    sbc_hourly = classify_demand_regimes(df, ["item_id"], period_col="ts", var_col="demand", freq="h")
    assert sbc_hourly.loc[0, "adi"] == pytest.approx(1.0)
    assert sbc_hourly.loc[0, "demand_regime_name"] == "smooth"


def test_stacked_wday_shifts_only_across_midnight_for_hourly():
    ticks = pd.date_range("2024-01-01 22:00", periods=30, freq="h")  # 2024-01-01 is Monday (dayofweek=0)
    df = pd.DataFrame({"item_id": "a", "ts": ticks, "demand": 2})
    cal = pd.DataFrame({"ts": pd.date_range("2024-01-01 00:00", periods=72, freq="h")})
    cal["wday"] = cal["ts"].dt.day_of_week  # 0..6

    ts = DiscreteTimeSeries(
        df,
        ["item_id"],
        "ts",
        "demand",
        lags=(1,),
        rolling_windows=(4,),
        num_future_targets=4,
        num_test_periods=2,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        fit_historical_distributions=False,
        freq="h",
    )
    ts.add_calendar_features(cal, day_of_week_col="wday", use_day_of_week_features=True)
    spec = HorizonStackSpec.from_time_series(ts, ts.feature_cols, ts.categorical_feature_cols)

    # Row at 2024-01-02 22:00 is Tuesday (wday=1):
    # h=0 -> 22:00 Tue (1), h=1 -> 23:00 Tue (1), h=2 -> 00:00 Wed (2), h=3 -> 01:00 Wed (2)
    row_df = ts.df[ts.df["ts"] == pd.Timestamp("2024-01-02 22:00")].reset_index(drop=True)
    idx0 = np.array([0], dtype=np.intp)
    X_st, _, _ = build_stacked_horizon_frame(row_df, spec, [idx0, idx0, idx0, idx0])
    assert X_st["wday"].astype(str).tolist() == ["1", "1", "2", "2"]


def test_end_to_end_hourly_glm_seasonal_empirical_ddlt_and_simulation():
    n_days = 31  # 2024-06-01 (Sat) .. 2024-07-01 (Mon), so 48h test window covers Sun Jun 30 + Mon Jul 01
    ticks = pd.date_range("2024-06-01 00:00", periods=24 * n_days, freq="h")
    rng = np.random.default_rng(99)
    # Strong weekly-hourly spike at Monday 10:00 (period mod 168 == 58 since 2024-06-01 is Saturday):
    is_peak = (ticks.day_of_week == 0) & (ticks.hour == 10)
    rows = []
    for sku, scale in [("sku_1", 1.0), ("sku_2", 2.0)]:
        lam = scale * np.where(is_peak, 12.0, np.where((ticks.hour >= 8) & (ticks.hour < 20), 2.0, 0.2))
        rows.append(
            pd.DataFrame(
                {
                    "store_id": "S1",
                    "item_id": sku,
                    "ts": ticks,
                    "demand": rng.poisson(lam),
                }
            )
        )
    sales = pd.concat(rows, ignore_index=True)

    ts = DiscreteTimeSeries(
        sales,
        ["store_id", "item_id"],
        "ts",
        "demand",
        lags=(1, 24, 168),
        rolling_windows=(24, 168),
        num_future_targets=12,  # 12 hours ahead covers max(L=6h) + R=4h = 10h
        num_test_periods=48,    # 2-day hourly evaluation window
        use_one_hot_encoding=True,
        downsample_zeros_frac=None,
        freq="h",
    )
    ts.add_feature_block(IntradayFeatureBlock(same_slot_windows=(7,), same_weekslot_weeks=(3,)))

    # 1. Seasonal EmpiricalQuantileForecaster inherits seasonal_period_=168 from ts.granularity:
    emp = EmpiricalQuantileForecaster(quantiles=(0.1, 0.5, 0.9, 0.95), method="seasonal", n_weeks=3)
    emp.fit(ts)
    assert emp.seasonal_period_ == 168
    emp_preds = emp.predict(ts)
    # Check Monday 10:00 prediction is substantially higher than Monday 03:00 prediction:
    mon_10 = emp_preds[emp_preds["ts"] == pd.Timestamp("2024-07-01 10:00")]["target_t_plus_0_mu"].mean()
    mon_03 = emp_preds[emp_preds["ts"] == pd.Timestamp("2024-07-01 03:00")]["target_t_plus_0_mu"].mean()
    assert mon_10 > mon_03 + 5.0

    # 2. GLMForecaster -> hourly DDLT (stochastic 4..6h lead time + 4h review cycle) -> calibration -> simulation:
    glm = GLMForecaster(hurdle=True)
    glm.fit(ts)
    lt_hours = DiscreteDistribution(np.array([0.25, 0.5, 0.25]), min_value=4)  # 4, 5, or 6 hours
    ddlt_df = compute_lead_time_demand(
        ts,
        glm,
        lead_time=lt_hours,
        lead_time_keys=None,
        cycle_time=4,
        return_distribution=True,
        pred_first_day=False,
    )
    assert len(ddlt_df) == 2 * 48

    cal_res = evaluate_ddlt_calibration(
        ddlt_df,
        history=ts.raw_df,
        lead_time=lt_hours,
        ts_id_cols=["store_id", "item_id"],
        cycle_time=4,
        period_col="ts",
        var_col="demand",
    )
    assert len(cal_res.row_df) > 0 and np.isfinite(cal_res.summary_df["crps"].iloc[0])

    # Attach price/cost to verify daily -> hourly holding_cost_rate scaling (0.024/day -> 0.001/hour):
    ddlt_econ = ddlt_df.assign(sell_price=10.0, purchase_cost=5.0, shortage_penalty=2.0)
    sim_res = simulate_inventory(
        ddlt_econ,
        lead_time=lt_hours,
        cycle_time=4,
        policy="quantile",
        service_level=0.95,
        period_col="ts",
        freq="h",
        holding_cost_rate=0.024,
        holding_cost_rate_unit="day",
        n_mc_simulations=20,
    )
    # 0.024 / 24 * 5.0 = 0.005 per closing unit per hour:
    assert sim_res.trajectory_df["unit_holding_cost"].iloc[0] == pytest.approx(0.005)
    assert 0.0 <= float(sim_res.summary_df["fill_rate"].iloc[0]) <= 1.0
    assert sim_res.mc_summary_df is not None and len(sim_res.mc_summary_df) == 5

    # King's seasonal policy on hourly data uses 168-hour seasonal period automatically:
    sim_kings = simulate_inventory(
        ddlt_econ.drop(columns=["demand_distribution"]),
        lead_time=lt_hours,
        cycle_time=4,
        policy="kings",
        kings_method="seasonal",
        kings_window=168 * 3,
        history=ts.raw_df,
        period_col="ts",
        freq="h",
    )
    assert (sim_kings.trajectory_df["target_inventory"] >= 0).all()


# ---------------------------------------------------------------------------
# 6. Period-generic API naming & legacy alias backward compatibility
# ---------------------------------------------------------------------------


def test_period_generic_parameters_and_legacy_aliases_across_library(tmp_path):
    from probabilistic_modeling import (
        CatBoostCountForecaster,
        CatBoostQuantileForecaster,
        InventorySimulator,
        PackedDDLTBundle,
        PanelSection,
        XGBoostMeanForecaster,
        XGBoostQuantileForecaster,
        build_panel_sections,
        generate_economic_scenario,
        load_forecaster,
    )

    ticks = pd.date_range("2025-01-01 00:00", periods=24 * 12, freq="h")
    rng = np.random.default_rng(123)
    rows = []
    price_rows = []
    for sku, p in [("SKU_1", 8.0), ("SKU_2", 14.0)]:
        dem = rng.poisson(1.5, size=len(ticks))
        rows.append(
            pd.DataFrame(
                {
                    "store_id": "S1",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_3",
                    "item_id": sku,
                    "ts": ticks,
                    "demand": dem,
                }
            )
        )
        price_rows.append(
            pd.DataFrame({"store_id": "S1", "item_id": sku, "ts": ticks, "sell_price": p})
        )
    sales = pd.concat(rows, ignore_index=True)
    prices = pd.concat(price_rows, ignore_index=True)

    # 1. DiscreteTimeSeries canonical `num_test_periods` + `log_periods_since_last_sale` vs `num_test_days` alias:
    ts_new = DiscreteTimeSeries(
        sales,
        ["store_id", "item_id"],
        "ts",
        "demand",
        lags=(1, 24),
        rolling_windows=(12, 24),
        num_future_targets=4,
        num_test_periods=24,
        include_zero_freq=True,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        freq="h",
    )
    ts_alias = DiscreteTimeSeries(
        sales,
        ["store_id", "item_id"],
        "ts",
        "demand",
        lags=(1, 24),
        rolling_windows=(12, 24),
        num_future_targets=4,
        num_test_days=24,
        include_zero_freq=True,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
        freq="h",
    )
    assert ts_new.num_test_periods == 24 and ts_new.num_test_days == 24
    assert ts_alias.num_test_periods == 24 and ts_alias.test_start_period == ts_new.test_start_period
    assert "log_periods_since_last_sale" in ts_new.feature_cols
    assert "log_days_since_last_sale" not in ts_new.feature_cols

    # Verify legacy saved feature_spec with `log_days_since_last_sale` still populates from `log_periods_since_last_sale`:
    legacy_spec = TimeSeriesFeatureSpec.from_dict(
        {
            **ts_new.feature_spec.to_dict(),
            "feature_cols": [
                "log_days_since_last_sale" if c == "log_periods_since_last_sale" else c
                for c in ts_new.feature_spec.feature_cols
            ],
        }
    )
    inf_legacy = legacy_spec.transform(sales, series_metadata=ts_new.series_metadata, num_test_periods=0)
    inf_modern = ts_new.transform(sales, num_test_periods=0)
    np.testing.assert_allclose(
        inf_legacy["log_days_since_last_sale"].to_numpy(),
        inf_modern["log_periods_since_last_sale"].to_numpy(),
    )

    # 2. classify_demand_regimes exposes both periods_* and days_* columns:
    reg_df = classify_demand_regimes(sales, ["store_id", "item_id"], period_col="ts", var_col="demand", freq="h")
    assert {"periods_available", "periods_with_sale", "days_available", "days_with_sale"}.issubset(reg_df.columns)

    # 3. Forecasters accept canonical period args + legacy aliases + round-trip via save/load_forecaster:
    cb = CatBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_periods=24,
        max_train_periods=168,
        catboost_params={"iterations": 20, "depth": 3, "verbose": 0},
    )
    cb.fit(ts_new)
    cb_dir = cb.save(tmp_path / "cb_bundle")
    cb_loaded = load_forecaster(cb_dir)
    assert cb_loaded.num_valid_periods == 24 and cb_loaded.max_train_periods == 168

    lt = DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)
    ddlt_first = cb_loaded.compute_ddlt(ts_new, lead_time=lt, cycle_time=1, return_distribution=True, pred_first_period=True)
    ddlt_all = cb_loaded.compute_ddlt(ts_new, lead_time=lt, cycle_time=1, return_distribution=True, pred_first_period=False)
    ddlt_alias = cb_loaded.compute_ddlt(ts_new, lead_time=lt, cycle_time=1, return_distribution=True, pred_first_day=False)
    assert len(ddlt_first) == 2 and len(ddlt_all) == 48 and len(ddlt_alias) == 48

    emp = EmpiricalQuantileForecaster(quantiles=(0.1, 0.5, 0.9), method="seasonal", n_seasons=2)
    emp.fit(ts_new)
    emp_dir = emp.save(tmp_path / "emp_bundle")
    emp_loaded = load_forecaster(emp_dir)
    assert emp_loaded.n_seasons == 2 and emp_loaded.n_weeks == 2

    xgb_q = XGBoostQuantileForecaster(
        quantiles=(0.1, 0.5, 0.9),
        num_valid_periods=18,
        max_train_periods=150,
        xgboost_params={"num_boost_round": 10, "max_depth": 3, "device": "cpu", "verbose_eval": False},
    )
    assert xgb_q.num_valid_periods == 18 and xgb_q.num_valid_days == 18
    xgb_m = XGBoostMeanForecaster(num_valid_periods=18, max_train_periods=150)
    assert xgb_m.num_valid_periods == 18 and xgb_m.max_train_periods == 150
    cbc = CatBoostCountForecaster(num_valid_periods=18, max_train_periods=150)
    assert cbc.num_valid_periods == 18 and cbc.max_train_periods == 150

    # 4. InventorySimulator, PackedDDLTBundle, and KPI summary columns:
    sim_obj = InventorySimulator(lead_time=lt, initial_inventory="target_period_0", warmup_periods=4, freq="h")
    lt_p = sim_obj.sample_lead_times(ddlt_all, n_periods=24, item_id_cols=["store_id", "item_id"])
    lt_d = sim_obj.sample_lead_times(ddlt_all, n_days=24, item_id_cols=["store_id", "item_id"])
    np.testing.assert_array_equal(lt_p, lt_d)

    sim_res = simulate_inventory(
        ddlt_all,
        lead_time=lt,
        policy="quantile",
        service_level=0.9,
        initial_inventory="target_period_0",
        warmup_periods=4,
        period_col="ts",
        freq="h",
    )
    assert int(sim_res.summary_df["n_periods"].iloc[0]) == 20
    assert int(sim_res.summary_df["n_item_periods"].iloc[0]) == 40
    assert int(sim_res.item_summary_df["n_periods"].iloc[0]) == 20

    ddlt_sorted = ddlt_all.sort_values(["store_id", "item_id", "ts"], ignore_index=True)
    packed = PackedDDLTBundle.from_distributions(ddlt_sorted["demand_distribution"], n_items=2, n_periods=24)
    assert packed.n_periods == 24 and packed.n_days == 24

    # 5. Causal economics with datetime `train_end_period`:
    cutoff_ts = ticks[-25]
    econ = generate_economic_scenario(
        sales_df=sales,
        prices_df=prices,
        scenario="retail_realistic",
        seed=42,
        train_end_period=cutoff_ts,
        budget_window=48,
        period_col="ts",
        var_col="demand",
    )
    assert len(econ.sku_economics_df) == 2 and len(econ.store_budgets_df) > 0

    # 6. PanelSection & build_panel_sections:
    secs = build_panel_sections(min_period=1, max_period=300, train_periods=120, test_periods=24, step_periods=60)
    assert len(secs) >= 2 and isinstance(secs[0], PanelSection)
    assert secs[0].train_periods == 120 and secs[0].test_periods == 24
    assert secs[0].train_end_period + 1 == secs[0].test_start_period


# ---------------------------------------------------------------------------
# 10. Configurable warm-up ("auto" & integer), native SBC counts, & freq economics
# ---------------------------------------------------------------------------


def test_warmup_auto_and_holding_cost_column_and_panel_section_warmup():
    lt = DiscreteDistribution(np.array([0.2, 0.5, 0.3]), min_value=2)  # max(L) = 4
    rows = []
    for item_id, h_cost in (("A", 0.15), ("B", 0.40)):
        for p in range(1, 21):
            rows.append(
                {
                    "store_id": "S1",
                    "item_id": item_id,
                    "period": p,
                    "target_t_plus_0": 3,
                    "target_inventory": 15,
                    "custom_hold": h_cost,
                }
            )
    panel = pd.DataFrame(rows)

    # 1. warmup_periods="auto" resolves to max(L) + cycle_time = 4 + 2 = 6 periods:
    res_auto = simulate_inventory(
        panel,
        lead_time=lt,
        cycle_time=2,
        policy="precomputed",
        warmup_periods="auto",
        holding_cost_per_unit="custom_hold",
        period_col="period",
        freq="W",
        random_seed=7,
    )
    assert res_auto.warmup_periods == 6 and res_auto.warmup_days == 6
    assert int(res_auto.summary_df["n_periods"].iloc[0]) == 20 - 6
    assert float(res_auto.summary_df["total_holding_cost"].iloc[0]) > 0.0

    # Verify per-item holding_cost_per_unit column name matches explicit unit_holding_cost:
    panel_explicit = panel.assign(unit_holding_cost=panel["custom_hold"])
    res_exp = simulate_inventory(
        panel_explicit,
        lead_time=lt,
        cycle_time=2,
        policy="precomputed",
        warmup_periods=6,
        period_col="period",
        freq="W",
        random_seed=7,
    )
    assert float(res_auto.summary_df["total_holding_cost"].iloc[0]) == pytest.approx(
        float(res_exp.summary_df["total_holding_cost"].iloc[0])
    )

    with pytest.raises(ValueError, match="warmup_periods='auto'"):
        simulate_inventory(
            panel[panel["period"] <= 5],
            lead_time=lt,
            cycle_time=2,
            policy="precomputed",
            warmup_periods="auto",
            period_col="period",
        )

    # 2. PanelSection accepts period-neutral keyword construction and warmup_periods:
    sec = PanelSection(
        section_id=1,
        name="sec_01",
        train_start_period=1,
        train_end_period=52,
        test_start_period=53,
        test_end_period=68,
        warmup_periods=4,
    )
    assert sec.warmup_periods == 4 and sec.warmup_days == 4
    assert sec.eval_start_period == 57 and sec.eval_start_day == 57
    assert sec.test_periods == 16 and sec.eval_periods == 12 and sec.eval_days == 12

    secs_w = build_panel_sections(min_period=1, max_period=120, train_periods=52, test_periods=16, warmup_periods=4)
    assert secs_w[0].warmup_periods == 4 and secs_w[0].eval_periods == 12


def test_sbc_native_periods_and_superdaily_launch_and_economics_freq_scaling():
    # 1. Sub-daily ("h") panel reports native hourly periods_available alongside daily days_available:
    ticks_h = pd.date_range("2024-06-01 00:00", periods=24 * 10, freq="h")
    dem_h = np.where(ticks_h.hour == 12, 5, 0)  # 1 sale hour per day across all 10 days
    df_h = pd.DataFrame({"store_id": "S1", "item_id": "SKU_H", "ts": ticks_h, "demand": dem_h})
    reg_h = classify_demand_regimes(df_h, ["store_id", "item_id"], period_col="ts", var_col="demand", freq="h")
    # First sale is at hour 12 of day 1 -> 240 - 12 = 228 native hourly periods available, 10 sale hours, 10 sale days:
    assert int(reg_h["periods_available"].iloc[0]) == 228
    assert int(reg_h["periods_with_sale"].iloc[0]) == 10
    assert int(reg_h["days_available"].iloc[0]) == 10
    assert int(reg_h["days_with_sale"].iloc[0]) == 10
    assert str(reg_h["demand_regime_name"].iloc[0]) == "smooth"

    # 2. Monthly ("MS") panel: SKU launched 6 months ago selling steadily every month is "smooth", not intermittent:
    months = pd.date_range("2022-01-01", periods=24, freq="MS")
    dem_m = np.array([0] * 18 + [10, 11, 9, 10, 12, 10])
    df_m = pd.DataFrame({"store_id": "S1", "item_id": "SKU_M", "month": months, "demand": dem_m})
    reg_m = classify_demand_regimes(df_m, ["store_id", "item_id"], period_col="month", var_col="demand", freq="MS")
    assert int(reg_m["periods_available"].iloc[0]) == 6
    assert float(reg_m["adi"].iloc[0]) == pytest.approx(1.0)
    assert str(reg_m["demand_regime_name"].iloc[0]) == "smooth"

    # 3. Economics scales daily department holding rates to native period rates (hourly vs daily vs weekly):
    prices_m = pd.DataFrame({"store_id": "S1", "item_id": "SKU_M", "month": months, "sell_price": 20.0})
    econ_m = generate_economic_scenario(
        sales_df=df_m,
        prices_df=prices_m,
        scenario="retail_realistic",
        seed=42,
        cycle_time=1,
        lead_time=1,
        budget_window=6,
        period_col="month",
        var_col="demand",
        freq="MS",
    )
    assert econ_m.freq == "MS"
    assert "period_holding_rate" in econ_m.sku_economics_df.columns
    # Monthly period_holding_rate is ~30.4375x daily_holding_rate:
    ratio_ms = float(
        econ_m.sku_economics_df["period_holding_rate"].iloc[0]
        / econ_m.sku_economics_df["daily_holding_rate"].iloc[0]
    )
    assert ratio_ms == pytest.approx(30.4375, rel=1e-3)

    prices_h = pd.DataFrame({"store_id": "S1", "item_id": "SKU_H", "ts": ticks_h, "sell_price": 10.0})
    df_d = (
        df_h.assign(day=df_h["ts"].dt.floor("D"))
        .groupby(["store_id", "item_id", "day"], as_index=False)["demand"]
        .sum()
    )
    prices_d = pd.DataFrame({"store_id": "S1", "item_id": "SKU_H", "day": df_d["day"], "sell_price": 10.0})
    econ_d = generate_economic_scenario(
        sales_df=df_d, prices_df=prices_d, scenario="retail_realistic", seed=11, period_col="day", freq="D"
    )
    econ_h = generate_economic_scenario(
        sales_df=df_h, prices_df=prices_h, scenario="retail_realistic", seed=11, period_col="ts", freq="h"
    )
    # Hourly unit_holding_cost per hour is 1/24 of the daily holding cost on the same underlying daily-smooth SKU:
    assert float(econ_h.sku_economics_df["daily_holding_rate"].iloc[0]) == pytest.approx(
        float(econ_d.sku_economics_df["daily_holding_rate"].iloc[0]), rel=1e-6
    )
    assert float(econ_h.sku_economics_df["period_holding_rate"].iloc[0]) == pytest.approx(
        float(econ_d.sku_economics_df["daily_holding_rate"].iloc[0]) / 24.0, rel=1e-6
    )
    # Homogeneous control preserves exact target critical fractile (0.90) on any frequency:
    econ_hom_h = generate_economic_scenario(
        sales_df=df_h, prices_df=prices_h, scenario="homogeneous_control", seed=11, cycle_time=24, period_col="ts", freq="h"
    )
    assert float(econ_hom_h.sku_economics_df["unconstrained_crit_fractile"].iloc[0]) == pytest.approx(0.90, abs=1e-5)

