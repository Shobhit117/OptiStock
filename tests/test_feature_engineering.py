"""Tests for the calendar sources, calendar dimension and feature blocks (`probabilistic_modeling.features`)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    CatBoostQuantileForecaster,
    DiscreteTimeSeries,
    GLMForecaster,
    TimeSeriesFeatureSpec,
    load_forecaster,
)
from probabilistic_modeling.features import (
    AnnualLagBlock,
    CalendarDimension,
    CalendarFeatureBlock,
    DemandStatsBlock,
    EventCalendar,
    EventLiftBlock,
    GregorianCalendar,
    HierarchyBlock,
    HinduCalendar,
    feature_block_from_config,
    source_from_config,
)

# ---------------------------------------------------------------------------
# Calendar sources
# ---------------------------------------------------------------------------


def test_gregorian_calendar_columns_and_payday():
    cal = GregorianCalendar(paydays=(1, -1), fourier_order=2, holidays=["2024-01-26"]).build(
        pd.date_range("2024-01-25", "2024-02-02")
    )
    row = cal.set_index("date")
    assert row.loc["2024-01-27", "is_weekend"] == 1  # Saturday
    assert row.loc["2024-01-26", "is_public_holiday"] == 1
    assert row.loc["2024-01-31", "is_payday"] == 1 and row.loc["2024-02-01", "is_payday"] == 1
    assert row.loc["2024-01-29", "days_to_payday"] == 2
    assert row.loc["2024-02-02", "days_since_payday"] == 1
    assert row.loc["2024-01-31", "days_to_month_end"] == 0
    assert {"doy_sin_1", "doy_cos_2"} <= set(cal.columns)
    np.testing.assert_allclose(cal["doy_sin_1"] ** 2 + cal["doy_cos_1"] ** 2, 1.0)


# Published (Delhi, Drik Panchang) dates for major festivals.
KNOWN_FESTIVALS = {
    "diwali": ["2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20"],
    "holi": ["2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14"],
    "raksha_bandhan": ["2022-08-11", "2023-08-30", "2024-08-19", "2025-08-09"],
    "sharad_navratri": ["2022-09-26", "2023-10-15", "2024-10-03", "2025-09-22"],
    "dussehra": ["2022-10-05", "2023-10-24", "2024-10-12", "2025-10-02"],
    "ganesh_chaturthi": ["2022-08-31", "2023-09-19", "2024-09-07", "2025-08-27"],
    "maha_shivaratri": ["2022-03-01", "2023-02-18", "2024-03-08", "2025-02-26"],
    "makar_sankranti": ["2022-01-14", "2023-01-15", "2024-01-15", "2025-01-14"],
}


def test_hindu_festival_dates_match_published_calendar():
    fest = HinduCalendar().festival_events("2022-01-01", "2025-12-31")
    for name, expected in KNOWN_FESTIVALS.items():
        got = fest.loc[fest["event_name"] == name, "date"].dt.strftime("%Y-%m-%d").tolist()
        assert got == expected, name


def test_hindu_calendar_tithi_masa_and_adhika():
    tbl = HinduCalendar().build(pd.date_range("2023-07-01", "2024-10-31")).set_index("date")
    # 2023 had an adhika Shravana (18 Jul - 16 Aug)
    assert tbl.loc["2023-07-25", "is_adhika_masa"] == 1 and tbl.loc["2023-07-25", "masa_name"] == "shravana"
    assert tbl.loc["2023-08-25", "is_adhika_masa"] == 0 and tbl.loc["2023-08-25", "masa_name"] == "shravana"
    assert tbl.loc["2024-10-17", "is_purnima"] == 1  # Sharad Purnima
    assert tbl.loc["2024-10-03", "is_navratri"] == 1 and tbl.loc["2024-10-03", "tithi"] == 1
    assert tbl["tithi"].between(1, 30).all()
    # Purnimanta reckoning advances the month name in Krishna paksha
    pt = HinduCalendar(month_scheme="purnimanta").build(pd.date_range("2024-10-25", "2024-10-25"))
    assert pt["masa_name"].iloc[0] == "kartika" and tbl.loc["2024-10-25", "masa_name"] == "ashvin"


def test_event_calendar_windows_tracking_and_wide_constructor():
    wide = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", "2024-01-31"),
            "event_name_1": [None] * 9 + ["sale"] + [None] * 21,
            "event_type_1": [None] * 9 + ["Commercial"] + [None] * 21,
        }
    )
    ev = EventCalendar.from_wide_calendar(wide, name_cols=["event_name_1"], type_cols=["event_type_1"], pre_window=3, post_window=2, track_events=["sale"])
    out = ev.build(pd.date_range("2024-01-01", "2024-01-20")).set_index("date")
    assert out.loc["2024-01-10", "is_event_day"] == 1 and out.loc["2024-01-10", "event_name"] == "sale"
    assert out.loc["2024-01-08", "days_to_event"] == 2 and out.loc["2024-01-08", "is_pre_event_window"] == 1
    assert out.loc["2024-01-08", "next_event_name"] == "sale"
    assert out.loc["2024-01-12", "is_post_event_window"] == 1 and out.loc["2024-01-13", "is_post_event_window"] == 0
    assert out.loc["2024-01-05", "days_to_sale"] == 5 and out.loc["2024-01-15", "days_to_sale"] == -5
    assert out.loc["2024-01-11", "event_phase"] == "post"

    multi = EventCalendar(events=[{"date": "2024-03-01", "event_name": "fest", "duration_days": 3}])
    m = multi.build(pd.date_range("2024-02-28", "2024-03-05")).set_index("date")
    assert m.loc["2024-03-03", "event_day_index"] == 3 and m.loc["2024-03-02", "event_duration"] == 3
    assert m.loc["2024-03-04", "is_event_day"] == 0 and m.loc["2024-03-04", "days_since_event"] == 1


def test_sources_round_trip_through_config():
    srcs = [GregorianCalendar(paydays=(7,)), HinduCalendar(month_scheme="purnimanta"), EventCalendar(events=[{"date": "2024-01-01", "event_name": "ny"}], hindu_festivals=HinduCalendar())]
    dates = pd.date_range("2024-01-01", "2024-03-01")
    for s in srcs:
        clone = source_from_config(json.loads(json.dumps(s.to_config())))
        pd.testing.assert_frame_equal(s.build(dates), clone.build(dates))


# ---------------------------------------------------------------------------
# Calendar dimension: annual anchors and the event-mismatch context
# ---------------------------------------------------------------------------


def _dimension(**kwargs) -> CalendarDimension:
    hindu = HinduCalendar()
    events = EventCalendar(hindu_festivals=HinduCalendar(festival_names=["diwali", "holi", "dhanteras"]), track_events=["diwali"])
    return CalendarDimension([GregorianCalendar(), hindu, events], **kwargs)


def test_dimension_anchors_align_moving_festivals_and_flag_mismatches():
    tab = _dimension(anchor_years=(1, 2)).build("2022-01-01", "2024-12-31").set_index("date")
    d = tab.loc["2024-10-31"]  # Diwali 2024; Diwali 2023 was 2023-11-12, 2022-10-24
    assert d["is_event_day"] == 1
    assert d["festival_y1_date"] == pd.Timestamp("2023-11-12") and d["festival_y1_event_match"] == 1
    assert d["festival_y2_date"] == pd.Timestamp("2022-10-24")
    assert d["hindu_y1_date"] == pd.Timestamp("2023-11-12")
    # weekday anchor (d - 364) was not Diwali: event this year only -> 'new'
    assert d["weekday_y1_is_event"] == 0 and d["weekday_y1_event_new"] == 1
    assert d["weekday_y1_event_transition"] == "new"
    # The day 364 days after Diwali 2023 is not an event day but its anchor was -> 'lost'
    lost = tab.loc[pd.Timestamp("2023-11-12") + pd.Timedelta(days=364)]
    assert lost["weekday_y1_is_event"] == 1 and lost["is_event_day"] == 0 and lost["weekday_y1_event_lost"] == 1
    # Gregorian anchor maps Feb 29 to Feb 28
    assert tab.loc["2024-02-29", "gregorian_y1_date"] == pd.Timestamp("2023-02-28")
    assert tab.loc["2024-03-10", "weekday_y1_weekday_match"] == 1
    # festival anchor falls back to the weekday anchor away from festivals
    far = tab.loc["2024-06-15"]
    assert far["festival_y1_matched"] == 0 and far["festival_y1_lag_days"] == 364


# ---------------------------------------------------------------------------
# Feature blocks on a synthetic panel
# ---------------------------------------------------------------------------


def _panel(seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", "2024-11-30")
    diwali = set(HinduCalendar(festival_names=["diwali"]).festival_events(dates.min(), dates.max())["date"])
    rows = []
    for item, cat, base in [("a", "x", 3.0), ("b", "x", 1.0), ("c", "y", 0.4)]:
        lam = np.where(dates.isin(list(diwali)), base * 6, base) * (1 + 0.3 * (dates.day_of_week >= 5))
        rows.append(pd.DataFrame({"item_id": item, "cat_id": cat, "date": dates, "demand": rng.poisson(lam)}))
    sales = pd.concat(rows, ignore_index=True)
    sales["day"] = (sales["date"] - dates[0]).dt.days + 1
    cal = pd.DataFrame({"day": np.arange(1, len(dates) + 60)})
    cal["date"] = dates[0] + pd.to_timedelta(cal["day"] - 1, unit="D")
    return sales, cal


def _blocks(dim: CalendarDimension):
    return [
        CalendarFeatureBlock(dim, columns=["day_of_week", "is_weekend", "doy_sin_1", "tithi", "is_ekadashi", "event_name", "days_to_diwali", "is_pre_event_window"]),
        AnnualLagBlock(dim, windows=(7,), stats=("lag", "mean", "normal_mean", "zero_freq", "event_frac"), context=("available", "is_event", "event_new", "event_lost", "event_transition")),
        EventLiftBlock(dim, hierarchy_col="cat_id"),
        DemandStatsBlock(windows=(7, 28), stats=("median", "max", "ewm", "nonzero_mean", "mean_ratio", "cv")),
        HierarchyBlock(level_cols=["cat_id"], windows=(7, 28)),
    ]


def _build_ts(sales, cal, one_hot=False, horizon=5, num_test_days=14):
    ts = DiscreteTimeSeries(
        sales, ["item_id", "cat_id"], "day", "demand", lags=(1, 7), rolling_windows=(7, 28),
        num_future_targets=horizon, num_test_days=num_test_days, include_zero_freq=True,
        use_one_hot_encoding=one_hot, downsample_zeros_frac=None, fit_historical_distributions=False,
    )
    for block in _blocks(_dimension()):
        ts.add_feature_block(block, calendar_df=cal)
    return ts


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def built(panel):
    sales, cal = panel
    return _build_ts(sales, cal)


def test_blocks_register_horizon_aligned_columns(built):
    ts = built
    assert "lag_festival_y1" in ts.feature_cols and "lag_festival_y1_lag_minus_4" in ts.feature_cols
    assert ts.target_horizon_map["lag_festival_y1_lag_minus_4"] == 4 and ts.target_horizon_map["lag_festival_y1"] == 0
    assert "event_name_lag_minus_2" in ts.categorical_feature_cols
    assert "weekday_y1_event_transition" in ts.categorical_feature_cols
    for c in ("rolling_median_7", "ewma_28", "nonzero_mean_28", "mean_ratio_7_28", "cat_id_share_28", "hist_event_lift"):
        assert c in ts.feature_cols
        assert c not in ts.target_horizon_map or c == "hist_event_lift"
    # horizon-h column at origin t equals the h=0 column of the row at t + h (same series)
    df = ts.df[ts.df["item_id"] == "a"].sort_values("day")
    df = df.assign(day_i=df["day"].astype(int)).set_index("day_i")
    for t in df.index[100:110]:
        for h in (1, 4):
            if t + h in df.index:
                for base in ("lag_hindu_y1", "tithi", "hist_event_lift", "days_to_diwali"):
                    assert df.at[t, f"{base}_lag_minus_{h}"] == pytest.approx(df.at[t + h, base])
    # Diwali 2024 (2024-10-31) has positive smoothed historical lift and the festival lag is a Diwali day
    diwali_day = (pd.Timestamp("2024-10-31") - pd.Timestamp("2021-01-01")).days + 1
    r = df.loc[diwali_day]
    assert r["event_name"] == "diwali" and r["hist_event_lift"] > 0.5 and r["hist_event_n"] == 3
    assert r["festival_y1_is_event"] == 1 and r["lag_festival_y1"] > r["lag_weekday_y1_normal_mean_7"]


def test_blocks_are_leak_free(panel):
    """Perturbing demand on/after origin day t must not change any feature of row t."""
    sales, cal = panel
    base = _build_ts(sales, cal, num_test_days=0)
    origin = int(sales["day"].max()) - 30
    pert = sales.copy()
    pert.loc[pert["day"] >= origin, "demand"] += 50
    alt = _build_ts(pert, cal, num_test_days=0)
    cols = base.feature_cols
    a = base.df[base.df["day"].astype(int) == origin].sort_values("item_id")[cols].to_numpy(dtype=float)
    b = alt.df[alt.df["day"].astype(int) == origin].sort_values("item_id")[cols].to_numpy(dtype=float)
    np.testing.assert_allclose(a, b)


def test_block_specs_replay_identically(built, panel):
    sales, _ = panel
    spec = TimeSeriesFeatureSpec.from_dict(json.loads(json.dumps(built.feature_spec.to_dict())))
    assert [b["kind"] for b in spec.block_specs] == ["calendar", "annual_lags", "event_lift", "demand_stats", "hierarchy"]
    out = spec.transform(sales, series_metadata=built.series_metadata, period="all", num_test_days=14)
    keys = ["item_id", "cat_id", "day"]
    cols = built.feature_cols + built.categorical_feature_cols
    left = built.df[keys + cols].astype({c: str for c in keys + built.categorical_feature_cols})
    right = out[keys + cols].astype({c: str for c in keys + built.categorical_feature_cols})
    m = left.merge(right, on=keys, suffixes=("", "_r"))
    assert len(m) == len(left)
    for c in built.feature_cols:
        np.testing.assert_allclose(m[c].to_numpy(float), m[f"{c}_r"].to_numpy(float), err_msg=c)
    for c in built.categorical_feature_cols:
        assert (m[c] == m[f"{c}_r"]).all(), c
    for cfg in spec.block_specs:
        assert feature_block_from_config(cfg).to_config() == cfg


def test_annual_lag_leak_guard_raises(panel):
    sales, cal = panel
    ts = DiscreteTimeSeries(sales, ["item_id", "cat_id"], "day", "demand", num_future_targets=20, num_test_days=7,
                            use_one_hot_encoding=False, downsample_zeros_frac=None, fit_historical_distributions=False)
    dim = CalendarDimension([GregorianCalendar()], anchors=("weekday",))
    with pytest.raises(ValueError, match="leak"):
        ts.add_feature_block(AnnualLagBlock(dim, windows=(701,)), calendar_df=cal)


def test_datetime_periods_need_no_calendar_mapping(panel):
    sales, _ = panel
    ts = DiscreteTimeSeries(sales, ["item_id", "cat_id"], "date", "demand", num_future_targets=3, num_test_days=7,
                            use_one_hot_encoding=True, downsample_zeros_frac=None, fit_historical_distributions=False)
    dim = CalendarDimension([GregorianCalendar(), EventCalendar(hindu_festivals=HinduCalendar(festival_names=["diwali"]))], anchors=("weekday", "festival"))
    created = ts.add_feature_block(CalendarFeatureBlock(dim, columns=["day_of_week", "event_name", "days_to_event"]))
    # one-hot mode: categorical columns become numeric dummies named so horizon families still collapse
    assert any(c.startswith("day_of_week_") and c.endswith("_lag_minus_2") for c in created)
    assert all(c in ts.feature_cols for c in created) and not ts.categorical_feature_cols


def test_models_train_and_predict_from_raw_with_blocks(built, panel, tmp_path):
    sales, cal = panel
    cb = CatBoostQuantileForecaster(quantiles=(0.1, 0.5, 0.9), num_valid_days=7, catboost_params={"iterations": 20, "depth": 3, "verbose": False})
    cb.fit(built)
    preds = cb.predict(built)
    assert np.isfinite(preds["target_t_plus_0_mu"]).all()
    cb.save(tmp_path / "cb")
    loaded = load_forecaster(tmp_path / "cb")
    p2 = loaded.predict_from_raw(sales, calendar_df=cal)
    assert len(p2) == 3 and np.isfinite(p2["target_t_plus_4_mu"]).all()

    sales_s, cal_s = panel
    ts_glm = DiscreteTimeSeries(
        sales_s, ["item_id", "cat_id"], "day", "demand", num_future_targets=3, num_test_days=7,
        use_one_hot_encoding=True, downsample_zeros_frac=None,
    )
    dim = _dimension(anchors=("festival",))
    ts_glm.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend", "is_event_day", "is_pre_event_window"]), calendar_df=cal_s)
    ts_glm.add_feature_block(AnnualLagBlock(dim, stats=("normal_mean",), context=("is_event", "event_new", "event_lost")), calendar_df=cal_s)
    glm = GLMForecaster(hurdle=True)
    glm.fit(ts_glm)
    out = glm.predict(ts_glm)
    assert np.isfinite(out["target_t_plus_2_mu"]).all()
