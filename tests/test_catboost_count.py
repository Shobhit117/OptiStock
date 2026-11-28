"""Unit tests for CatBoostCountForecaster (Poisson / NB2 / zero-hurdle parametric GBT)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from probabilistic_modeling import (
    CatBoostCountForecaster,
    DiscreteDistribution,
    DiscreteTimeSeries,
    evaluate_forecast_pit,
    load_forecaster,
    populate_model_quantiles,
)
from probabilistic_modeling.models.catboost_count import (
    fit_nb2_alpha,
    fit_ztnb2_alpha,
    zt_lambda_from_conditional_mean,
)


def test_nb2_alpha_mle_recovers_true_dispersion():
    rng = np.random.default_rng(3)
    mu = rng.uniform(0.5, 6.0, size=30_000)
    alpha_true = 0.4
    n = 1.0 / alpha_true
    y = rng.negative_binomial(n, n / (n + mu))
    a_hat = fit_nb2_alpha(y, mu)
    assert a_hat == pytest.approx(alpha_true, rel=0.1)
    # Poisson data -> alpha collapses towards the lower bound:
    y_p = rng.poisson(mu)
    assert fit_nb2_alpha(y_p, mu) < 0.02
    assert fit_nb2_alpha(y_p[:10], mu[:10], min_rows=50) is None


@pytest.mark.parametrize("alpha", [0.0, 0.3, 2.0])
def test_zero_truncated_inversion_matches_conditional_mean(alpha):
    m = np.array([1.05, 1.5, 2.0, 4.0, 15.0])
    lam = zt_lambda_from_conditional_mean(m, alpha)
    if alpha > 0:
        p0 = (1.0 + alpha * lam) ** (-1.0 / alpha)
    else:
        p0 = np.exp(-lam)
    np.testing.assert_allclose(lam / (1.0 - p0), m, rtol=1e-6)


def test_ztnb2_alpha_mle_recovers_true_dispersion():
    rng = np.random.default_rng(11)
    lam = rng.uniform(0.5, 5.0, size=60_000)
    alpha_true = 0.6
    n = 1.0 / alpha_true
    y = rng.negative_binomial(n, n / (n + lam))
    pos = y > 0
    p0 = (1.0 + alpha_true * lam) ** (-n)
    cond_mean = lam / (1.0 - p0)
    a_hat = fit_ztnb2_alpha(y[pos], cond_mean[pos])
    assert a_hat == pytest.approx(alpha_true, rel=0.15)


def _make_count_panel(n_items: int = 6, n_days: int = 160, seed: int = 0) -> DiscreteTimeSeries:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_items):
        base = 0.15 if k < 2 else 2.5 + k
        for d in range(1, n_days + 1):
            mu = base * (1.4 if d % 7 in (0, 1) else 1.0)
            r = 2.0
            rows.append(
                {
                    "store_id": "S1",
                    "cat_id": "FOODS" if k % 2 == 0 else "HOBBIES",
                    "dept_id": "D1",
                    "item_id": f"I{k}",
                    "day": d,
                    "demand": int(rng.negative_binomial(r, r / (r + mu))),
                }
            )
    cal = pd.DataFrame({"day": range(1, n_days + 10), "wday": [((d - 1) % 7) + 1 for d in range(1, n_days + 10)]})
    ts = DiscreteTimeSeries(
        pd.DataFrame(rows),
        ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7, 28),
        num_future_targets=3,
        num_test_days=7,
        use_one_hot_encoding=False,
        downsample_zeros_frac=0.5,
        include_zero_freq=True,
        fit_historical_distributions=True,
    )
    ts.add_calendar_features(cal, "wday")
    return ts


@pytest.mark.parametrize(
    "distribution,hurdle",
    [("poisson", False), ("nbinom", False), ("nbinom", True), ("poisson", True)],
)
def test_catboost_count_forecaster_end_to_end(tmp_path, distribution, hurdle):
    ts = _make_count_panel()
    cb = CatBoostCountForecaster(
        distribution=distribution,
        hurdle=hurdle,
        num_valid_days=14,
        min_alpha_rows=40,
        catboost_params={"iterations": 40, "depth": 4, "verbose": False},
    )
    model = cb.fit(ts)
    expected_stages = {"zero", "positive"} if hurdle else {"mean"}
    assert set(model.models[()].keys()) == expected_stages

    preds = cb.predict(ts)
    for t in ts.target_cols:
        mu = preds[f"{t}_mu"].to_numpy()
        alpha = preds[f"{t}_alpha"].to_numpy()
        assert np.all(np.isfinite(mu)) and np.all(mu >= 0)
        if distribution == "poisson":
            assert np.all(alpha == 0.0)
        else:
            assert np.all(alpha > 0.0)
        if hurdle:
            pi = preds[f"{t}_pi"].to_numpy()
            lam = preds[f"{t}_lambda"].to_numpy()
            assert np.all((pi >= 0) & (pi <= 1)) and np.all(lam > 0)
            # mu = pi * E[Y | Y > 0] with E[Y | Y > 0] = lambda / (1 - p0):
            p0 = np.where(alpha > 0, (1 + alpha * lam) ** (-1 / np.where(alpha > 0, alpha, 1)), np.exp(-lam))
            np.testing.assert_allclose(mu, pi * lam / (1 - p0), rtol=1e-4)

    # Low-volume items get lower means than high-volume items:
    t0 = ts.target_cols[0]
    low = preds.loc[preds["item_id"].isin(["I0", "I1"]), f"{t0}_mu"].mean()
    high = preds.loc[~preds["item_id"].isin(["I0", "I1"]), f"{t0}_mu"].mean()
    assert low < high

    # Exact quantiles + PIT reuse the GLM Numba kernels:
    q = populate_model_quantiles(preds, ts.target_cols, quantiles=(0.1, 0.5, 0.9))
    assert (q[f"{t0}_q0.9"] >= q[f"{t0}_q0.5"]).all()
    pit = evaluate_forecast_pit(preds, ts.target_cols, levels=(0.5, 0.9), quantiles=(0.1, 0.5, 0.9))
    overall = pit.summary_df[(pit.summary_df["group"] == "overall") & (pit.summary_df["target"] == "all_horizons")]
    assert np.isfinite(overall["crps"].iloc[0])

    lt = {"S1": DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)}
    ddlt = cb.compute_ddlt(ts, lead_time=lt, lead_time_keys=["store_id"], cycle_time=1, pred_first_day=False)
    assert len(ddlt) == len(preds) and (ddlt["target_inventory"] >= 0).all()

    bundle = tmp_path / f"cb_count_{distribution}_{hurdle}"
    cb.save(bundle)
    loaded = load_forecaster(bundle)
    assert isinstance(loaded, CatBoostCountForecaster)
    assert loaded.distribution == distribution and loaded.hurdle == hurdle
    preds2 = loaded.predict(ts)
    for t in ts.target_cols:
        np.testing.assert_allclose(preds[f"{t}_mu"], preds2[f"{t}_mu"])
        np.testing.assert_allclose(preds[f"{t}_alpha"], preds2[f"{t}_alpha"])


def test_catboost_count_rejects_bad_arguments():
    with pytest.raises(ValueError, match="distribution"):
        CatBoostCountForecaster(distribution="gamma")
    with pytest.raises(ValueError, match="stacked_zero_subsample_frac"):
        CatBoostCountForecaster(stacked_zero_subsample_frac=0.0)
    assert CatBoostCountForecaster(distribution="NB2").distribution == "nbinom"


def test_nb_dispersion_estimated_on_validation_is_larger_than_poisson_calibrated():
    """NB2 dispersion should be clearly positive on genuinely overdispersed data (r = 2 -> alpha = 0.5)."""
    ts = _make_count_panel(n_items=8, n_days=200, seed=5)
    cb = CatBoostCountForecaster(
        distribution="nbinom",
        num_valid_days=21,
        min_alpha_rows=40,
        catboost_params={"iterations": 60, "depth": 4, "verbose": False},
    )
    model = cb.fit(ts)
    pooled = np.asarray(model.alpha_table["__all__"]["__all__"])
    assert np.all(pooled > 0.15)
    assert stats.describe(pooled).mean < 2.0
