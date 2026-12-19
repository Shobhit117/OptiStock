from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from opti_stock import (
    DDLTCalculator,
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    SUPPORTED_DISTRS,
    XGBoostCountForecaster,
    XGBoostHurdleForecaster,
    XGBoostQuantileForecaster,
    compute_best_fit_distribution,
    conditional_tail_mean_parametric,
    fit_hurdle_nbinom,
    fit_hurdle_poisson,
    hurdle_nbinom_dist,
    hurdle_poisson_dist,
    load_forecaster,
)
from opti_stock.distributions import probability_utils as prob
from opti_stock.distributions.discrete import _compute_best_fit_python


def _sample_hurdle_poisson(rng: np.random.Generator, pi: float, lam: float, size: int) -> np.ndarray:
    out = np.zeros(size, dtype=np.int64)
    active = rng.random(size) < pi
    n_act = int(active.sum())
    if n_act > 0:
        # Rejection sample ZTP(lam):
        vals = np.empty(n_act, dtype=np.int64)
        filled = 0
        while filled < n_act:
            draws = rng.poisson(lam, size=(n_act - filled) * 2 + 16)
            pos = draws[draws > 0]
            take = min(len(pos), n_act - filled)
            vals[filled : filled + take] = pos[:take]
            filled += take
        out[active] = vals
    return out


def _sample_hurdle_nbinom(rng: np.random.Generator, pi: float, lam: float, alpha: float, size: int) -> np.ndarray:
    out = np.zeros(size, dtype=np.int64)
    active = rng.random(size) < pi
    n_act = int(active.sum())
    if n_act > 0:
        r = 1.0 / alpha
        p = r / (r + lam)
        vals = np.empty(n_act, dtype=np.int64)
        filled = 0
        while filled < n_act:
            draws = stats.nbinom(r, p).rvs(size=(n_act - filled) * 2 + 16, random_state=rng)
            pos = draws[draws > 0]
            take = min(len(pos), n_act - filled)
            vals[filled : filled + take] = pos[:take]
            filled += take
        out[active] = vals
    return out


def test_hurdle_poisson_and_nbinom_dist_properties():
    assert "hurdle_poisson" in SUPPORTED_DISTRS
    assert "hurdle_nbinom" in SUPPORTED_DISTRS

    for dist, params in [
        (hurdle_poisson_dist, (0.35, 3.2, 0)),
        (hurdle_poisson_dist, (1.0, 2.5, 2)),
        (hurdle_poisson_dist, (0.0, 2.0, 0)),
        (hurdle_nbinom_dist, (0.30, 4.5, 0.45)),
        (hurdle_nbinom_dist, (0.40, 3.0, 0.0)),  # alpha=0 Poisson limit
        (hurdle_nbinom_dist, (0.65, 5.0, 0.8, 3)),  # shifted loc=3
    ]:
        grid = np.arange(-1, 80)
        pmf = dist.pmf(grid, *params)
        assert np.all(pmf >= 0.0)
        assert np.isclose(pmf.sum() + dist.sf(79, *params), 1.0, atol=1e-12)

        cdf = dist.cdf(grid, *params)
        sf = dist.sf(grid, *params)
        assert np.allclose(cdf + sf, 1.0, atol=1e-12)
        assert np.allclose(cdf, np.cumsum(pmf), atol=1e-10)

        num_mean = float(np.dot(np.arange(0, 250), dist.pmf(np.arange(0, 250), *params)))
        assert np.isclose(dist.mean(*params), num_mean, rtol=1e-4, atol=1e-5)

        for q in (0.05, 0.35, 0.50, 0.90, 0.99):
            k_q = int(dist.ppf(q, *params))
            assert dist.cdf(k_q, *params) >= q - 1e-12
            assert dist.cdf(k_q - 1, *params) < q + 1e-12


def test_hurdle_fitters_and_best_fit_selection():
    rng = np.random.default_rng(123)

    hp_data = _sample_hurdle_poisson(rng, pi=0.28, lam=4.2, size=8000)
    pi_hat, lam_hat, loc_hat = fit_hurdle_poisson(hp_data)
    assert loc_hat == 0
    assert abs(pi_hat - 0.28) < 0.02
    assert abs(lam_hat - 4.2) < 0.20

    hnb_data = _sample_hurdle_nbinom(rng, pi=0.24, lam=5.0, alpha=0.55, size=10000)
    hnb_params = fit_hurdle_nbinom(hnb_data)
    assert len(hnb_params) == 3
    assert abs(hnb_params[0] - 0.24) < 0.02
    assert abs(hnb_params[1] - 5.0) < 0.45
    assert abs(hnb_params[2] - 0.55) < 0.15

    # Numba single-series best-fit matches Python reference across all 7 families:
    for sample in (
        hp_data,
        hnb_data,
        rng.poisson(3.5, size=2000),
        rng.integers(2, 9, size=2000),
        np.zeros(50, dtype=np.int64),
    ):
        bf_nb, p_nb = compute_best_fit_distribution(sample)
        bf_py, p_py = _compute_best_fit_python(sample)
        assert bf_nb == bf_py
        assert np.allclose(p_nb, p_py, atol=1e-9)

    bf_hnb, _ = compute_best_fit_distribution(hnb_data)
    assert bf_hnb == "hurdle_nbinom"


def test_hurdle_discrete_distribution_algebra_and_ddlt_fallback():
    d = DiscreteDistribution.from_parametric("hurdle_nbinom", (0.35, 4.0, 0.5), tol=1e-6)
    assert d.min == 0
    assert np.isclose(d.pmf[0], 0.65, atol=1e-12)
    assert np.isclose(d.mean(), hurdle_nbinom_dist.mean(0.35, 4.0, 0.5), rtol=1e-4)

    # Shifting a 3-param hurdle_nbinom appends loc without mutating alpha:
    shifted = d.shift(4, inplace=False)
    assert shifted.min == 4
    assert shifted.best_fit_params == (0.35, 4.0, 0.5, 4)
    assert np.isclose(shifted.mean(), d.mean() + 4.0, rtol=1e-4)

    # Coarsen & split_bins round-trip via SUPPORTED_DISTRS['hurdle_nbinom']:
    coarse = d.merge_bins(3, inplace=False)
    fine = coarse.split_bins(inplace=False)
    assert fine.bin_size == 1
    assert np.isclose(fine.pmf.sum(), 1.0)

    # DDLTCalculator fallback when L + R (4) > forecast horizon H (2):
    lt = DiscreteDistribution(np.array([0.5, 0.5]), min_value=2)
    calc = DDLTCalculator(lt, cycle_time=1)
    pred_df = pd.DataFrame(
        {
            "item_id": ["sku_1"],
            "day": [10],
            "target_t_plus_0_mu": [1.5],
            "target_t_plus_0_alpha": [0.3],
            "target_t_plus_1_mu": [1.6],
            "target_t_plus_1_alpha": [0.3],
            "best_fit": ["hurdle_nbinom"],
            "distr_param_0": [0.35],
            "distr_param_1": [4.0],
            "distr_param_2": [0.5],
        }
    )
    ddlt_res = calc.from_glm_group(
        pred_df, lt, ["target_t_plus_0", "target_t_plus_1"], return_distribution=True, period_col="day"
    )
    ddlt_dist = ddlt_res["demand_distribution"].iloc[0]
    expected_fallback_mean = hurdle_nbinom_dist.mean(0.35, 4.0, 0.5)
    # L+R is 3 (w.p. 0.5) or 4 (w.p. 0.5); horizons 0 & 1 have means 1.5, 1.6; horizons >=2 use fallback:
    expected_total_mean = 1.5 + 1.6 + 1.0 * expected_fallback_mean + 0.5 * expected_fallback_mean
    assert np.isclose(ddlt_dist.mean(), expected_total_mean, rtol=1e-3)


def test_conditional_tail_mean_formula_and_edge_cases():
    # 1. Exact textbook Poisson(4) milk stockout at c = 3:
    exact_milk = (4.0 - 20.0 * np.exp(-4.0)) / (1.0 - 13.0 * np.exp(-4.0))
    got_milk = conditional_tail_mean_parametric("poisson", (4.0, 0), 3)
    assert np.isclose(got_milk, exact_milk, atol=1e-13)

    # 2. Full-day stockout c = 0 returns unconditional mean mu:
    assert np.isclose(conditional_tail_mean_parametric("poisson", (4.0, 0), 0), 4.0, atol=1e-13)
    hnb_params = (0.30, 4.5, 0.5)
    assert np.isclose(
        conditional_tail_mean_parametric("hurdle_nbinom", hnb_params, 0),
        hurdle_nbinom_dist.mean(*hnb_params),
        atol=1e-12,
    )

    # 3. Direct numerical brute-force check across all 7 families at multiple censoring caps:
    grid = np.arange(0, 400)
    families = [
        ("nbinom", (3.5, 0.4, 0)),
        ("binom", (12, 0.35, 0)),
        ("poisson", (5.2, 0)),
        ("geom", (0.25, -1)),
        ("uniform", (0, 10, 0)),
        ("hurdle_poisson", (0.4, 3.8, 0)),
        ("hurdle_nbinom", (0.35, 4.2, 0.6)),
    ]
    for name, params in families:
        pmf = np.asarray(SUPPORTED_DISTRS[name].pmf(grid, *params), dtype=np.float64)
        for c in (0, 1, 3, 7):
            mask = grid >= c
            ref = float(np.dot(grid[mask], pmf[mask]) / pmf[mask].sum())
            got = conditional_tail_mean_parametric(name, params, c)
            assert np.isclose(got, ref, rtol=1e-5, atol=1e-6), f"Mismatch for {name} at c={c}"

    # 4. Bounded support cap exceeded (c > max_support) safely returns c (never divides by zero):
    assert conditional_tail_mean_parametric("uniform", (0, 6, 0), 9) == 9.0
    assert conditional_tail_mean_parametric("binom", (5, 0.4, 0), 8) == 8.0

    # 5. Far upper tail (P(D >= 40) ~ 1e-26 for Poisson(4)) uses ratio recurrence without 0/0 cancellation:
    far = conditional_tail_mean_parametric("poisson", (4.0, 0), 40)
    assert 40.08 < far < 40.20

    # 6. DiscreteDistribution.conditional_tail_mean method agrees:
    dd = DiscreteDistribution.from_parametric("hurdle_nbinom", (0.35, 4.2, 0.6), tol=1e-8)
    assert np.isclose(dd.conditional_tail_mean(4), conditional_tail_mean_parametric("hurdle_nbinom", (0.35, 4.2, 0.6), 4))


def test_right_censored_em_recovers_true_demand_distribution():
    rng = np.random.default_rng(7)
    true_demand = rng.poisson(9.0, size=3000)
    shelf_cap = rng.integers(5, 9, size=3000)
    obs_sales = np.minimum(true_demand, shelf_cap)
    is_cens = (true_demand >= shelf_cap).astype(np.uint8)

    # Raw censored average is severely biased downward (~6.2 vs 9.0):
    assert obs_sales.mean() < 6.6
    names, pcols = prob.fit_best_parametric_batch(
        obs_sales.astype(np.int64),
        np.array([0, len(obs_sales)], dtype=np.int64),
        flat_censored=is_cens,
        em_iters=8,
    )
    did = prob.DISTR_NAME_TO_ID[names[0]]
    p_pad = np.nan_to_num(pcols[0], nan=0.0)
    recovered_mean = prob._parametric_mean_numba(did, p_pad[0], p_pad[1], p_pad[2], 0.0)
    assert abs(recovered_mean - true_demand.mean()) < 0.35


def test_discrete_time_series_oos_optionality_and_censoring_modes():
    rng = np.random.default_rng(99)
    n_days = 180
    true_d = rng.poisson(6.0, size=n_days)
    avail = np.where(rng.random(n_days) < 0.45, 0, 8)  # 45% full-day stockouts + cap at 8
    sales = np.minimum(true_d, avail)
    is_oos = (sales >= avail).astype(int)

    df = pd.DataFrame(
        {
            "item_id": ["sku_fast"] * n_days,
            "day": np.arange(1, n_days + 1),
            "demand": sales,
            "stockout": is_oos,
            "in_stock": 1 - is_oos,
            "avail_qty": avail,
        }
    )

    # 1. Default (no censoring column supplied): OOS de-censoring is 100% off
    ts_off = DiscreteTimeSeries(
        df[["item_id", "day", "demand"]],
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=14,
        downsample_zeros_frac=None,
    )
    assert ts_off.oos_decensoring_active_ is False
    assert "is_censored" not in ts_off.df.columns
    assert "demand_raw" not in ts_off.df.columns
    # Due to 45% stockout zeros, raw series is misclassified as intermittent (ADI > 1.32):
    assert ts_off.series_metadata["demand_regime_name"].iloc[0] in ("intermittent", "lumpy")

    # 2. Explicit decensor_oos=False ignores stockout_col completely:
    ts_explicit_off = DiscreteTimeSeries(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=14,
        downsample_zeros_frac=None,
        stockout_col="stockout",
        decensor_oos=False,
    )
    assert ts_explicit_off.oos_decensoring_active_ is False
    pd.testing.assert_frame_equal(ts_off.df, ts_explicit_off.df)

    # 3. All 3 censoring input conventions produce identical de-censored features & targets:
    ts_so = DiscreteTimeSeries(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=14,
        downsample_zeros_frac=None,
        stockout_col="stockout",
    )
    ts_in = DiscreteTimeSeries(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=14,
        downsample_zeros_frac=None,
        in_stock_col="in_stock",
    )
    ts_av = DiscreteTimeSeries(
        df,
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=14,
        downsample_zeros_frac=None,
        available_stock_col="avail_qty",
    )
    assert ts_so.oos_decensoring_active_ is True
    pd.testing.assert_frame_equal(ts_so.df, ts_in.df)
    pd.testing.assert_frame_equal(ts_so.df, ts_av.df)

    # De-censoring restores true `smooth` SBC classification on the fast-moving SKU!
    assert ts_so.series_metadata["demand_regime_name"].iloc[0] == "smooth"

    # Test-window (`is_test == 1`) targets strictly retain raw observed sales (zero evaluation corruption):
    test_rows = ts_so.df[ts_so.df["is_test"] == 1]
    assert np.array_equal(test_rows["target_t_plus_0"].to_numpy(), test_rows["demand_raw"].to_numpy())
    # Meanwhile training-window censored targets were de-censored upward:
    train_cens = ts_so.df[(ts_so.df["is_test"] == 0) & (ts_so.df["is_censored"] == 1)]
    assert len(train_cens) > 0
    assert np.all(train_cens["target_t_plus_0"].to_numpy() > train_cens["demand_raw"].to_numpy())
    # And `raw_df["demand"]` remains untouched raw observations:
    assert np.array_equal(ts_so.raw_df["demand"].to_numpy(), sales)


def test_oos_decensoring_eliminates_forecast_bias_and_persists_across_models(tmp_path: Path):
    rng = np.random.default_rng(2026)
    n_days = 240
    rows = []
    for sku_idx, true_mu in enumerate((7.5, 0.45)):
        for d in range(1, n_days + 1):
            if sku_idx == 0:
                true_y = int(rng.poisson(true_mu))
                # Training window (days <= 220) suffers heavy stockouts; test window is fully stocked!
                avail = int(rng.choice([0, 4, 5, 25], p=[0.20, 0.35, 0.25, 0.20])) if d <= 220 else 50
            else:
                # Intermittent SKU so fractional c=0 OOS expectation (0 < mu < 1) exercises Hurdle stages!
                true_y = int(_sample_hurdle_nbinom(rng, pi=0.22, lam=2.0, alpha=0.4, size=1)[0])
                avail = 0 if (d <= 220 and rng.random() < 0.30) else 20
            obs_y = min(true_y, avail)
            rows.append(
                {
                    "item_id": f"sku_{sku_idx}",
                    "day": d,
                    "demand": obs_y,
                    "avail_stock": avail,
                    "true_demand": true_y,
                }
            )
    panel = pd.DataFrame(rows)

    ts_naive = DiscreteTimeSeries(
        panel[["item_id", "day", "demand"]],
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7, 14),
        num_future_targets=3,
        num_test_periods=20,
        downsample_zeros_frac=None,
    )
    ts_decens = DiscreteTimeSeries(
        panel[["item_id", "day", "demand", "avail_stock"]],
        ts_id_cols=["item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7, 14),
        num_future_targets=3,
        num_test_periods=20,
        downsample_zeros_frac=None,
        available_stock_col="avail_stock",
    )

    fast_true_test_mean = float(panel[(panel["item_id"] == "sku_0") & (panel["day"] > 220)]["true_demand"].mean())

    for name, model_naive, model_dec in [
        ("glm_hurdle", GLMForecaster(hurdle=True), GLMForecaster(hurdle=True)),
        (
            "xgb_count",
            XGBoostCountForecaster(distribution="nbinom", xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
            XGBoostCountForecaster(distribution="nbinom", xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
        ),
        (
            "xgb_hurdle",
            XGBoostHurdleForecaster(distribution="nbinom", xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
            XGBoostHurdleForecaster(distribution="nbinom", xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
        ),
        (
            "xgb_quantile",
            XGBoostQuantileForecaster(quantiles=(0.1, 0.5, 0.9), xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
            XGBoostQuantileForecaster(quantiles=(0.1, 0.5, 0.9), xgboost_params={"n_estimators": 40, "max_depth": 3, "device": "cpu"}),
        ),
    ]:
        model_naive.fit(ts_naive)
        model_dec.fit(ts_decens)

        p_naive = model_naive.predict(ts_naive)
        p_dec = model_dec.predict(ts_decens)

        mu_col = "target_t_plus_0_mu"
        naive_fast_mu = float(p_naive[p_naive["item_id"] == "sku_0"][mu_col].mean())
        dec_fast_mu = float(p_dec[p_dec["item_id"] == "sku_0"][mu_col].mean())

        # De-censored model predicts substantially higher unconstrained demand and much closer to true 7.5:
        assert dec_fast_mu > naive_fast_mu + 1.2, f"{name}: {dec_fast_mu} vs {naive_fast_mu}"
        assert abs(dec_fast_mu - fast_true_test_mean) < abs(naive_fast_mu - fast_true_test_mean)

        # Verify save -> load_forecaster -> predict_from_raw round-trip with OOS replay:
        save_dir = tmp_path / f"saved_{name}"
        model_dec.save(save_dir)
        reloaded = load_forecaster(save_dir)
        raw_recent = panel[panel["day"] <= 220][["item_id", "day", "demand", "avail_stock"]].copy()
        p_raw = reloaded.predict_from_raw(raw_recent)
        assert len(p_raw) == 2
        assert float(p_raw[p_raw["item_id"] == "sku_0"][mu_col].iloc[0]) > naive_fast_mu + 1.0

        # Also verifypredict_from_raw gracefully succeeds even if stockout column is absent at inference time:
        p_raw_no_col = reloaded.predict_from_raw(raw_recent[["item_id", "day", "demand"]])
        assert len(p_raw_no_col) == 2
