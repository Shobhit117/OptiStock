"""
Core forecaster class hierarchy and extensible forecaster registry (`models/base.py`).

Class Hierarchy
---------------
- :class:`BaseForecaster`: Shared multi-horizon training, feature-spec replay (`transform`,
  `predict_from_raw`), bundle persistence (`save`, `load`), and typed output contract
  (:meth:`forecast_schema`).
- :class:`PointForecaster` (:class:`BaseForecaster`): Semantic base class for conditional-mean
  or point forecasters (such as :class:`XGBoostMeanForecaster`) that predict ``<target>_mu``
  without claiming full DDLT convolution support (preserving Liskov substitution).
- :class:`ProbabilisticForecaster` (:class:`BaseForecaster`): Adds full predictive distribution
  capabilities (:meth:`compute_ddlt` and :meth:`predict_quantiles`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence, TYPE_CHECKING, TypeVar

import pandas as pd

from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.distributions.quantile import DEFAULT_QUANTILES
from opti_stock.models.contracts import ForecastRepresentation, ForecastSchema

if TYPE_CHECKING:
    from opti_stock.time_series import DiscreteTimeSeries, TimeSeriesFeatureSpec

_F = TypeVar("_F", bound="type[BaseForecaster]")

# Maps forecaster_type -> concrete class or lazy "module.path:ClassName" string:
_FORECASTER_REGISTRY: dict[str, type[BaseForecaster] | str] = {}


def register_forecaster(forecaster_type: str | None = None) -> Callable[[_F], _F]:
    """
    Class decorator registering a :class:`BaseForecaster` subclass under ``forecaster_type``
    so :func:`load_forecaster` resolves it automatically without hardcoded ``if/elif`` branches.
    """

    def _decorator(cls: _F) -> _F:
        key = str(forecaster_type or getattr(cls, "forecaster_type", "")).strip()
        if not key or key == "base":
            raise ValueError(f"Cannot register {cls.__name__} without a non-empty 'forecaster_type'.")
        cls.forecaster_type = key
        _FORECASTER_REGISTRY[key] = cls
        return cls

    return _decorator


def register_lazy_forecaster(forecaster_type: str, import_target: str) -> None:
    """
    Register a ``"package.module:ClassName"`` target that is imported only when requested,
    keeping optional heavy backends (`catboost`, `xgboost`) lazy at import time.
    """
    if forecaster_type not in _FORECASTER_REGISTRY:
        _FORECASTER_REGISTRY[forecaster_type] = import_target


def get_forecaster_class(forecaster_type: str) -> type["BaseForecaster"]:
    """Resolve a registered forecaster class by its ``forecaster_type`` identifier."""
    entry = _FORECASTER_REGISTRY.get(forecaster_type)
    if entry is None:
        raise KeyError(
            f"Unknown forecaster_type {forecaster_type!r}. "
            f"Registered forecasters: {sorted(_FORECASTER_REGISTRY)}."
        )
    if isinstance(entry, str):
        mod_path, cls_name = entry.split(":", 1)
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
        _FORECASTER_REGISTRY[forecaster_type] = cls
        return cls
    return entry


def registered_forecasters() -> tuple[str, ...]:
    """Return the sorted tuple of all registered ``forecaster_type`` identifiers."""
    return tuple(sorted(_FORECASTER_REGISTRY))


class BaseForecaster(ABC):
    """
    Abstract base class for all multi-horizon demand forecasters (both point and probabilistic).

    Provides shared training-context binding, inference input resolution, raw-data feature
    replay (`transform`, `predict_from_raw`), bundle metadata persistence, and typed output
    schema introspection (`forecast_schema`).
    """

    forecaster_type: str = "base"

    def __init__(self) -> None:
        self.target_cols_: list[str] = []
        self.feature_cols_: list[str] = []
        self.cat_feature_cols_: list[str] = []
        self.ts_id_cols_: list[str] = []
        self.period_col_: str = "day"
        self.var_col_: str = "demand"
        self.feature_spec_: "TimeSeriesFeatureSpec | None" = None
        self.series_metadata_: pd.DataFrame | None = None

    @property
    def is_probabilistic(self) -> bool:
        """Whether this forecaster produces full predictive distributions supporting `compute_ddlt`."""
        return False

    def forecast_schema(self, target_cols: Sequence[str] | None = None) -> ForecastSchema:
        """Return the typed :class:`ForecastSchema` describing `predict()` output columns."""
        targets = tuple(target_cols) if target_cols is not None else tuple(self.target_cols_)
        return ForecastSchema(
            target_cols=targets,
            representation=ForecastRepresentation.POINT,
            forecaster_type=self.forecaster_type,
        )

    def _attach_schema(
        self,
        pred_df: pd.DataFrame,
        target_cols: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Attach this forecaster's :class:`ForecastSchema` to ``pred_df.attrs['forecast_schema']``."""
        return self.forecast_schema(target_cols=target_cols).attach(pred_df)

    def _bind_training_context(self, ts: "DiscreteTimeSeries") -> None:
        """Captures column lists, `feature_spec`, and `series_metadata` from `ts` during `fit()`."""
        self.target_cols_ = list(ts.target_cols)
        self.feature_cols_ = list(ts.feature_cols)
        self.cat_feature_cols_ = list(ts.categorical_feature_cols)
        self.ts_id_cols_ = list(ts.ts_id_cols)
        self.period_col_ = ts.period_col
        self.var_col_ = ts.var_col
        self.feature_spec_ = ts.feature_spec
        self.series_metadata_ = ts.series_metadata.copy() if not ts.series_metadata.empty else None

    def _resolve_inference_inputs(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        period: Any = None,
        fallback_target_cols: list[str] | None = None,
        fallback_feature_cols: list[str] | None = None,
    ) -> tuple[pd.DataFrame, list[str], list[str], str]:
        """
        Resolves the inference DataFrame, target columns, feature columns, and period column
        whether the caller passed a `DiscreteTimeSeries`, a standalone `pd.DataFrame`, or both.
        """
        if isinstance(ts, pd.DataFrame):
            if df is None:
                df = ts
            ts = None

        target_cols = (
            list(ts.target_cols)
            if ts is not None
            else (list(self.target_cols_) if self.target_cols_ else list(fallback_target_cols or []))
        )
        feature_cols = (
            list(ts.feature_cols)
            if ts is not None
            else (list(self.feature_cols_) if self.feature_cols_ else list(fallback_feature_cols or []))
        )
        period_col = ts.period_col if ts is not None else self.period_col_

        if df is not None:
            test_data = df.copy()
            if period is not None and period_col in test_data.columns:
                if isinstance(period, (list, tuple, set, pd.Series, pd.Index)) or hasattr(period, "__array__"):
                    test_data = test_data[test_data[period_col].isin(list(period))].copy()
                else:
                    test_data = test_data[test_data[period_col] == period].copy()
        elif ts is not None:
            test_data = ts.get_inference_data(period=period)
        else:
            raise ValueError("Provide either a 'DiscreteTimeSeries' or an inference DataFrame 'df'.")

        # Attach training series metadata (overdispersion, best_fit, distr_param_*) if missing:
        meta = self.series_metadata_
        if meta is None and ts is not None and not ts.series_metadata.empty:
            meta = ts.series_metadata
        if meta is not None and not meta.empty:
            join_keys = [c for c in self.ts_id_cols_ if c in meta.columns and c in test_data.columns]
            if not join_keys and ts is not None:
                join_keys = [c for c in ts.ts_id_cols if c in meta.columns and c in test_data.columns]
            missing_meta_cols = [c for c in meta.columns if c not in join_keys and c not in test_data.columns]
            if join_keys and missing_meta_cols:
                meta_sub = meta[join_keys + missing_meta_cols].drop_duplicates(subset=join_keys).copy()
                for k in join_keys:
                    meta_sub[k] = meta_sub[k].astype(test_data[k].dtype)
                test_data = pd.merge(test_data, meta_sub, on=join_keys, how="left")
                for int_col in ("overdispersion", "positive_overdispersion", "velocity_tier"):
                    if int_col in missing_meta_cols and int_col in test_data.columns:
                        test_data[int_col] = test_data[int_col].fillna(0).astype(int)
                if "demand_regime" in missing_meta_cols and "demand_regime" in test_data.columns:
                    test_data["demand_regime"] = test_data["demand_regime"].fillna(2).astype(int)
                if "demand_regime_name" in missing_meta_cols and "demand_regime_name" in test_data.columns:
                    test_data["demand_regime_name"] = (
                        test_data["demand_regime_name"]
                        .astype(str)
                        .replace({"nan": "intermittent", "None": "intermittent"})
                        .astype("category")
                    )

        return test_data, target_cols, feature_cols, period_col

    def transform(
        self,
        sales_df: pd.DataFrame,
        calendar_df: pd.DataFrame | None = None,
        external_features: dict[str, pd.DataFrame] | pd.DataFrame | None = None,
        period: Any = None,
        num_test_periods: int = 0,
        num_test_days: int | None = None,
    ) -> pd.DataFrame:
        """
        Transforms raw `sales_df` and external feature tables into an inference-ready
        feature DataFrame using the `feature_spec_` and `series_metadata_` captured
        during training.
        """
        if self.feature_spec_ is None:
            raise ValueError("No 'feature_spec_' bound to this forecaster. Fit or load a forecaster first.")
        return self.feature_spec_.transform(
            sales_df=sales_df,
            series_metadata=self.series_metadata_,
            calendar_df=calendar_df,
            external_features=external_features,
            period=period,
            num_test_periods=num_test_periods,
            num_test_days=num_test_days,
        )

    def predict_from_raw(
        self,
        sales_df: pd.DataFrame,
        calendar_df: pd.DataFrame | None = None,
        external_features: dict[str, pd.DataFrame] | pd.DataFrame | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """
        End-to-end reusable inference from raw `sales_df` + covariates without
        requiring the original training `DiscreteTimeSeries`.
        """
        inf_df = self.transform(
            sales_df=sales_df,
            calendar_df=calendar_df,
            external_features=external_features,
            period=period,
            num_test_periods=0,
        )
        return self.predict(df=inf_df)

    def _save_base_context(self, out_dir: Path, extra_meta: dict[str, Any] | None = None) -> None:
        """Writes `forecaster_meta.json`, `feature_spec.json`, and `series_metadata.csv` to `out_dir`."""
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "forecaster_type": self.forecaster_type,
            "target_cols": self.target_cols_,
            "feature_cols": self.feature_cols_,
            "cat_feature_cols": self.cat_feature_cols_,
            "ts_id_cols": self.ts_id_cols_,
            "period_col": self.period_col_,
            "var_col": self.var_col_,
            "forecast_schema": self.forecast_schema().to_dict(),
            **(extra_meta or {}),
        }
        with open(out_dir / "forecaster_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if self.feature_spec_ is not None:
            self.feature_spec_.save(out_dir / "feature_spec.json")
        if self.series_metadata_ is not None and not self.series_metadata_.empty:
            self.series_metadata_.to_csv(out_dir / "series_metadata.csv", index=False)

    def _load_base_context(self, out_dir: Path, meta: dict[str, Any]) -> None:
        """Restores `target_cols_`, `feature_cols_`, `feature_spec_`, and `series_metadata_` from `out_dir`."""
        from opti_stock.time_series import TimeSeriesFeatureSpec

        self.target_cols_ = list(meta.get("target_cols", []))
        self.feature_cols_ = list(meta.get("feature_cols", []))
        self.cat_feature_cols_ = list(meta.get("cat_feature_cols", []))
        self.ts_id_cols_ = list(meta.get("ts_id_cols", []))
        self.period_col_ = str(meta.get("period_col", "day"))
        self.var_col_ = str(meta.get("var_col", "demand"))
        spec_path = out_dir / "feature_spec.json"
        if spec_path.exists():
            self.feature_spec_ = TimeSeriesFeatureSpec.load(spec_path)
        series_meta_path = out_dir / "series_metadata.csv"
        if series_meta_path.exists():
            self.series_metadata_ = pd.read_csv(series_meta_path)

    @abstractmethod
    def fit(self, ts: "DiscreteTimeSeries") -> Any:
        ...

    @abstractmethod
    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: Any = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """
        Predicts every forecast horizon. `model` optionally overrides the fitted model
        container (`GLMModel` / coefficient table for GLMs, `CatBoostQuantileModel` for CatBoost).
        """
        ...

    @abstractmethod
    def save(self, out_dir: Path | str) -> Path:
        ...

    @classmethod
    @abstractmethod
    def load(cls, out_dir: Path | str) -> "BaseForecaster":
        ...


class PointForecaster(BaseForecaster):
    """
    Abstract base class for multi-horizon conditional-mean / point forecasters.

    Subclasses (such as :class:`XGBoostMeanForecaster`) predict expected values ``<target>_mu``
    for cycle-stock / King's safety-stock policies without implementing discrete DDLT convolution.
    """

    @property
    def is_probabilistic(self) -> bool:
        return False


class ProbabilisticForecaster(BaseForecaster):
    """
    Abstract base class for multi-horizon probabilistic demand forecasters supporting full
    predictive distributions, quantile extraction, and Demand-During-Lead-Time (DDLT) propagation.
    """

    @property
    def is_probabilistic(self) -> bool:
        return True

    def predict_quantiles(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        model: Any = None,
        period: Any = None,
        tol: float = 1e-4,
    ) -> pd.DataFrame:
        """
        Predict across all horizons and ensure calibrated ``<target>_q<tau>`` quantile columns
        are populated regardless of whether the underlying model is parametric or quantile-based.
        """
        from opti_stock.evaluation.forecast_evaluation import populate_model_quantiles

        pred_df = self.predict(ts=ts, df=df, model=model, period=period)
        schema = ForecastSchema.from_dataframe(pred_df, target_cols=self.target_cols_ or None)
        if not schema.target_cols:
            return pred_df
        return populate_model_quantiles(pred_df, schema.target_cols, quantiles=quantiles, tol=tol)

    @abstractmethod
    def compute_ddlt(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        lead_time: dict[Any, DiscreteDistribution] | DiscreteDistribution | None = None,
        lead_time_keys: list[str] | None = None,
        cycle_time: int = 1,
        service_levels: pd.DataFrame | None = None,
        return_distribution: bool = False,
        pred_first_period: bool = True,
        df: pd.DataFrame | None = None,
        model: Any = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """Shared signature for all probabilistic forecasters (`model` has the same meaning as in `predict`)."""
        ...


def _apply_ddlt_across_groups(
    predictions: pd.DataFrame,
    lead_time: dict[Any, DiscreteDistribution] | DiscreteDistribution,
    lead_time_keys: list[str] | None,
    service_levels: pd.DataFrame | None,
    return_distribution: bool,
    group_fn: Callable[[pd.DataFrame, DiscreteDistribution], pd.DataFrame],
) -> pd.DataFrame:
    """
    Internal helper that attaches optional per-item/group `service_levels` and applies
    `group_fn(gdf, lt_distr)` either to the entire `predictions` DataFrame (when `lead_time`
    is a single `DiscreteDistribution`) or per `lead_time_keys` group.
    """
    if not return_distribution:
        if service_levels is not None:
            join_cols = [col for col in service_levels.columns if col != "service_level"]
            predictions = pd.merge(predictions, service_levels, on=join_cols, how="left").fillna(
                {"service_level": 0.95}
            )
        elif "service_level" not in predictions.columns:
            predictions["service_level"] = 0.95

    if isinstance(lead_time, DiscreteDistribution) or not lead_time_keys:
        lt_distr = lead_time if isinstance(lead_time, DiscreteDistribution) else next(iter(lead_time.values()))
        return group_fn(predictions, lt_distr)

    cols = predictions.columns.to_list()
    return predictions.groupby(lead_time_keys, as_index=False, observed=True)[cols].apply(
        lambda x: group_fn(x, lead_time[x.name])
    )


# Pre-register built-in forecasters lazily so `load_forecaster` works without eager GBT imports:
register_lazy_forecaster("glm", "opti_stock.models.glm:GLMForecaster")
register_lazy_forecaster("catboost", "opti_stock.models.catboost_forecaster:CatBoostQuantileForecaster")
register_lazy_forecaster("catboost_count", "opti_stock.models.catboost_count:CatBoostCountForecaster")
register_lazy_forecaster("xgboost", "opti_stock.models.xgboost_quantile:XGBoostQuantileForecaster")
register_lazy_forecaster("xgboost_count", "opti_stock.models.xgboost_count:XGBoostCountForecaster")
register_lazy_forecaster("xgboost_hurdle", "opti_stock.models.xgboost_count:XGBoostHurdleForecaster")
register_lazy_forecaster("xgboost_mean", "opti_stock.models.xgboost_mean:XGBoostMeanForecaster")
register_lazy_forecaster("empirical", "opti_stock.models.baseline:EmpiricalQuantileForecaster")
register_lazy_forecaster("regime_router", "opti_stock.models.router:RegimeRouterForecaster")
register_lazy_forecaster(
    "legacy_per_horizon_catboost",
    "opti_stock.models.legacy:LegacyPerHorizonCatBoostForecaster",
)
