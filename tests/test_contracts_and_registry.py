"""
Tests for modular `models/` architecture, `BaseForecaster` vs `PointForecaster` vs `ProbabilisticForecaster`
Liskov hierarchy, typed `ForecastSchema` contracts, `@register_forecaster` extensibility, and
`time_series.py` import decoupling + `DeprecationWarning` wrappers.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from probabilistic_modeling import (
    BaseForecaster,
    CatBoostCountForecaster,
    CatBoostQuantileForecaster,
    DDLTCalculator,
    DiscreteDistribution,
    DiscreteTimeSeries,
    EmpiricalQuantileForecaster,
    ForecastRepresentation,
    ForecastSchema,
    GLMForecaster,
    PointForecaster,
    ProbabilisticForecaster,
    RegimeRouterForecaster,
    XGBoostMeanForecaster,
    XGBoostQuantileForecaster,
    compute_forecasting_metrics,
    compute_lead_time_demand,
    evaluate_forecast_pit,
    evaluate_quantile_forecasts,
    load_forecaster,
    register_forecaster,
    registered_forecasters,
)
from probabilistic_modeling.models.base import _FORECASTER_REGISTRY


def _make_synthetic_panel(n_days: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for d in range(1, n_days + 1):
        rows.append({"store_id": "S1", "cat_id": "FOODS", "item_id": "FAST", "day": d, "demand": int(rng.poisson(7.0))})
        rows.append(
            {
                "store_id": "S1",
                "cat_id": "FOODS",
                "item_id": "INTERM",
                "day": d,
                "demand": int(rng.poisson(3.0)) if d % 4 == 0 else 0,
            }
        )
    return pd.DataFrame(rows)


def test_time_series_and_contracts_import_isolation():
    """Importing `time_series` or `models.base`/`models.contracts` must not load statsmodels, catboost, or glm."""
    code = (
        "import sys; "
        "import probabilistic_modeling.time_series; "
        "import probabilistic_modeling.models.base; "
        "import probabilistic_modeling.models.contracts; "
        "loaded = {m for m in ('statsmodels', 'catboost', 'xgboost', 'probabilistic_modeling.models.glm') if m in sys.modules}; "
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


def test_liskov_forecaster_hierarchy_and_point_forecaster_guards():
    xgb_mean = XGBoostMeanForecaster(num_valid_periods=7)
    assert isinstance(xgb_mean, BaseForecaster)
    assert isinstance(xgb_mean, PointForecaster)
    assert not isinstance(xgb_mean, ProbabilisticForecaster)
    assert xgb_mean.is_probabilistic is False
    assert not hasattr(xgb_mean, "compute_ddlt")

    schema = xgb_mean.forecast_schema(["target_t_plus_0", "target_t_plus_1"])
    assert schema.representation == ForecastRepresentation.POINT
    assert schema.supports_ddlt is False

    for prob_fc in (
        GLMForecaster(),
        CatBoostQuantileForecaster(),
        CatBoostCountForecaster(),
        XGBoostQuantileForecaster(),
        EmpiricalQuantileForecaster(),
    ):
        assert isinstance(prob_fc, BaseForecaster)
        assert isinstance(prob_fc, ProbabilisticForecaster)
        assert prob_fc.is_probabilistic is True

    # PointForecaster is rejected cleanly by RegimeRouterForecaster and compute_lead_time_demand:
    with pytest.raises(TypeError, match="ProbabilisticForecaster"):
        RegimeRouterForecaster(primary_forecaster=xgb_mean)  # type: ignore[arg-type]

    lt = DiscreteDistribution(np.array([0.5, 0.5]), min_value=1)
    with pytest.raises(TypeError, match="PointForecaster"):
        compute_lead_time_demand(None, xgb_mean, lead_time=lt, lead_time_keys=None, cycle_time=1)


def test_forecast_schema_across_glm_catboost_router_ddlt_and_pit():
    sales = _make_synthetic_panel(n_days=60)
    ts = DiscreteTimeSeries(
        sales,
        ts_id_cols=["store_id", "cat_id", "item_id"],
        period_col="day",
        var_col="demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=3,
        num_test_periods=6,
        use_one_hot_encoding=False,
        downsample_zeros_frac=None,
    )

    # 1. GLM (standard & hurdle) attaches PARAMETRIC_GLM / PARAMETRIC_HURDLE schema + supports predict_quantiles:
    glm_std = GLMForecaster(train_groups=["store_id"], hurdle=False)
    glm_std.fit(ts)
    pred_std = glm_std.predict(ts)
    s_std = pred_std.attrs["forecast_schema"]
    assert isinstance(s_std, ForecastSchema)
    assert s_std.representation == ForecastRepresentation.PARAMETRIC_GLM
    assert s_std.supports_ddlt is True

    pred_std_q = glm_std.predict_quantiles(ts, quantiles=(0.1, 0.5, 0.9))
    assert "target_t_plus_0_q0.9" in pred_std_q.columns

    glm_h = GLMForecaster(train_groups=["store_id"], hurdle=True)
    glm_h.fit(ts)
    pred_h = glm_h.predict(ts)
    assert pred_h.attrs["forecast_schema"].representation == ForecastRepresentation.PARAMETRIC_HURDLE

    # 2. DDLTCalculator.from_schema_group dispatches on ForecastSchema automatically:
    lt = DiscreteDistribution(np.array([0.6, 0.4]), min_value=1)
    ddlt_via_schema = DDLTCalculator(lt, cycle_time=1).from_schema_group(
        pred_h, lt, return_distribution=True, pred_first_period=True, period_col="day"
    )
    ddlt_direct = DDLTCalculator(lt, cycle_time=1).from_glm_group(
        pred_h, lt, list(ts.target_cols), return_distribution=True, pred_first_period=True, period_col="day"
    )
    np.testing.assert_allclose(
        ddlt_via_schema["demand_distribution"].iloc[0].pmf,
        ddlt_direct["demand_distribution"].iloc[0].pmf,
    )

    # Point-only DataFrame is rejected by DDLTCalculator.from_schema_group:
    point_df = pred_std[["store_id", "item_id", "day", *s_std.mean_cols()]].copy()
    ForecastSchema(ts.target_cols, ForecastRepresentation.POINT, forecaster_type="xgboost_mean").attach(point_df)
    with pytest.raises(TypeError, match="point forecasts"):
        DDLTCalculator(lt, cycle_time=1).from_schema_group(point_df, lt, period_col="day")

    # 3. RegimeRouterForecaster (CatBoostCount primary + Empirical intermittent) uses HYBRID ForecastSchema
    #    with NO private `_pit_use_quantiles` column in pred_df:
    router = RegimeRouterForecaster(
        primary_forecaster=CatBoostCountForecaster(
            distribution="nbinom",
            hurdle=False,
            num_valid_periods=7,
            catboost_params={"iterations": 20, "depth": 3, "verbose": 0},
        ),
        intermittent_forecaster=EmpiricalQuantileForecaster(quantiles=(0.1, 0.5, 0.9), window=28, horizon=3),
        intermittent_regimes=("intermittent",),
        quantiles=(0.1, 0.5, 0.9),
    )
    router.fit(ts, history=sales)
    r_preds = router.predict(ts)
    assert "_pit_use_quantiles" not in r_preds.columns
    r_schema = r_preds.attrs["forecast_schema"]
    assert r_schema.is_hybrid
    assert r_schema.route_map == {
        "primary": ForecastRepresentation.PARAMETRIC_GLM.value,
        "intermittent": ForecastRepresentation.QUANTILES.value,
    }

    pit_res = evaluate_forecast_pit(r_preds, ts.target_cols, quantiles=(0.1, 0.5, 0.9))
    assert int(pit_res.summary_df.loc[pit_res.summary_df["target"] == "all_horizons", "n_obs"].iloc[0]) > 0

    # evaluate_quantile_forecasts & compute_forecasting_metrics infer columns from ForecastSchema when omitted:
    q_eval = evaluate_quantile_forecasts(r_preds, ts.target_cols)
    assert set(q_eval["quantile"].unique()) == {0.1, 0.5, 0.9}
    re_metrics = compute_forecasting_metrics(r_preds.copy(), list(ts.target_cols))
    assert "abs_diff" in re_metrics.columns


def test_custom_forecaster_registration_and_load_forecaster(tmp_path: Path):
    """Any custom @register_forecaster class round-trips through load_forecaster() without touching library code."""

    @register_forecaster("_test_const_poisson")
    class _ConstPoissonForecaster(ProbabilisticForecaster):
        def __init__(self, rate: float = 2.5):
            super().__init__()
            self.rate = float(rate)

        def forecast_schema(self, target_cols=None) -> ForecastSchema:
            targets = tuple(target_cols) if target_cols is not None else tuple(self.target_cols_)
            return ForecastSchema(targets, ForecastRepresentation.PARAMETRIC_GLM, forecaster_type=self.forecaster_type)

        def fit(self, ts: DiscreteTimeSeries):
            self._bind_training_context(ts)
            return self

        def predict(self, ts=None, df=None, model=None, period=None) -> pd.DataFrame:
            out, target_cols, _, _ = self._resolve_inference_inputs(ts=ts, df=df, period=period)
            schema = self.forecast_schema(target_cols)
            for t in target_cols:
                out[schema.mean_col(t)] = self.rate
                out[schema.alpha_col(t)] = 0.0
            compute_forecasting_metrics(out, target_cols, schema.mean_cols(target_cols))
            return schema.attach(out)

        def compute_ddlt(
            self,
            ts=None,
            lead_time=None,
            lead_time_keys=None,
            cycle_time: int = 1,
            service_levels=None,
            return_distribution: bool = False,
            pred_first_period: bool = True,
            df=None,
            model=None,
            period=None,
            max_service_level=None,
            *,
            pred_first_day=None,
        ) -> pd.DataFrame:
            preds = self.predict(ts=ts, df=df, period=period)
            return DDLTCalculator(lead_time, cycle_time).from_schema_group(
                preds, lead_time, return_distribution=return_distribution, pred_first_period=pred_first_period, period_col=self.period_col_
            )

        def save(self, out_dir: Path | str) -> Path:
            p = Path(out_dir)
            self._save_base_context(p, extra_meta={"rate": self.rate})
            return p

        @classmethod
        def load(cls, out_dir: Path | str) -> "_ConstPoissonForecaster":
            p = Path(out_dir)
            meta = json.loads((p / "forecaster_meta.json").read_text(encoding="utf-8"))
            obj = cls(rate=float(meta["rate"]))
            obj._load_base_context(p, meta)
            return obj

    try:
        assert "_test_const_poisson" in registered_forecasters()
        sales = _make_synthetic_panel(n_days=30)
        ts = DiscreteTimeSeries(
            sales,
            ["store_id", "item_id"],
            "day",
            "demand",
            lags=(1, 7),
            rolling_windows=(7,),
            num_future_targets=2,
            num_test_periods=3,
            downsample_zeros_frac=None,
            fit_historical_distributions=False,
        )
        fc = _ConstPoissonForecaster(rate=4.2).fit(ts)
        bundle = fc.save(tmp_path / "custom_fc")
        loaded = load_forecaster(bundle)
        assert isinstance(loaded, _ConstPoissonForecaster)
        assert loaded.rate == pytest.approx(4.2)

        raw_pred = loaded.predict_from_raw(sales, period=30)
        assert len(raw_pred) == 2
        assert np.allclose(raw_pred["target_t_plus_0_mu"], 4.2)
    finally:
        _FORECASTER_REGISTRY.pop("_test_const_poisson", None)


def test_deprecated_time_series_train_predict_wrappers_emit_warning():
    sales = _make_synthetic_panel(n_days=35)
    ts = DiscreteTimeSeries(
        sales,
        ["store_id", "item_id"],
        "day",
        "demand",
        lags=(1, 7),
        rolling_windows=(7,),
        num_future_targets=2,
        num_test_periods=3,
        downsample_zeros_frac=None,
    )
    with pytest.warns(DeprecationWarning, match="GLMForecaster"):
        model_df = ts.train_glm(train_groups=["store_id"])
    with pytest.warns(DeprecationWarning, match="GLMForecaster"):
        preds = ts.predict_glm(model_df)
    assert len(preds) == 6 and "target_t_plus_0_mu" in preds.columns
