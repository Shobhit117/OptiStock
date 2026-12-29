"""Serializable feature engineering specification (`TimeSeriesFeatureSpec`) for inference replay."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from opti_stock.time_granularity import parse_time_granularity


def _parse_serialized_dict(val: Any) -> Any:
    """
    Parses a dictionary that was serialized to CSV either as JSON or as a Python literal string.

    What it does
    ------------
    Returns `val` unchanged if it is already a `dict` or non-string; otherwise attempts
    `json.loads(val)` first and falls back to `ast.literal_eval(val)`.

    Why it is needed
    ----------------
    When a DataFrame containing dictionary cells (such as GLM coefficient dictionaries
    per horizon in `GLMForecaster.model_data`) is saved to CSV via `df.to_csv()`, Pandas
    formats each dictionary using Python's `repr()` (single quotes) rather than strict JSON
    (double quotes). Supporting both JSON and `ast.literal_eval` makes CSV round-tripping
    reliable.

    Where it is used
    ----------------
    - `load_glm_model_data` in this module.
    - `GLMModel.from_dataframe` in `models/forecasters.py`.
    """
    if isinstance(val, dict):
        return val
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except (json.JSONDecodeError, TypeError):
        return ast.literal_eval(val)

@dataclass
class CalendarFeatureSpec:
    """
    Serializable specification for calendar features attached to a `DiscreteTimeSeries` panel.

    What it does
    ------------
    Records the arguments passed to `DiscreteTimeSeries.add_calendar_features` so the exact
    same calendar feature transformation can be replayed on new data during inference.

    Where it is used
    ----------------
    Stored in `TimeSeriesFeatureSpec.calendar_specs` and replayed inside
    `TimeSeriesFeatureSpec.transform`.
    """
    day_of_week_col: str | None = None
    use_week_end_feature: bool = False
    use_day_of_week_features: bool = True
    weekend_values: list[Any] | None = None
    future_horizons: list[int] | None = None

@dataclass
class ExternalFeatureSpec:
    """
    Serializable specification for an external covariate merged onto a `DiscreteTimeSeries` panel.

    What it does
    ------------
    Records the arguments passed to `DiscreteTimeSeries.add_feature` (`feature_name`,
    `join_on`, `is_cat_feature`, `default_value`, `lags`, `rolling_windows`,
    `relative_rolling_windows`, `align_to_target_horizon`) so external covariates
    (such as prices, promotions, or SNAP indicators) can be merged and lagged
    identically at inference time.

    Where it is used
    ----------------
    Stored in `TimeSeriesFeatureSpec.external_specs` and replayed inside
    `TimeSeriesFeatureSpec.transform`.
    """
    feature_name: str
    join_on: list[str]
    is_cat_feature: bool = False
    default_value: Any = None
    lags: list[int] | None = None
    rolling_windows: list[int] | None = None
    relative_rolling_windows: list[int] | None = None
    align_to_target_horizon: bool = False

@dataclass
class TimeSeriesFeatureSpec:
    """
    Serializable feature-engineering specification learned from a training
    `DiscreteTimeSeries` panel.

    What it does
    ------------
    Captures every hyperparameter and column list produced during training panel construction:
    - Series identifier, period, and target variable column names (`ts_id_cols`, `period_col`, `var_col`),
    - Lag and rolling window configurations (`lags`, `rolling_windows`, `include_std_dev`,
      `include_zero_freq`, `include_trend_features`, `apply_log_transformation`),
    - Series-level metadata flags (`use_best_fit_feature`, `use_one_hot_encoding`, `trim_leading_zeros`),
    - Ordered history of `add_calendar_features` (`calendar_specs`) and `add_feature` (`external_specs`) calls,
    - Exact resulting `feature_cols`, `categorical_feature_cols`, `target_cols`,
      `future_lead_horizon_map` (mapping future-known lead features to their lead offset `h`),
      and `target_horizon_map` (mapping target-day aligned features strictly to horizon `h`).

    Why it is needed
    ----------------
    In production, a trained forecaster is saved to disk and later loaded in a separate
    process to score newly arrived raw sales and covariate tables. Without `TimeSeriesFeatureSpec`,
    callers would have to manually reconstruct the entire `DiscreteTimeSeries` pipeline and risk
    feature-column mismatches (e.g., missing one-hot dummy levels or re-estimating historical
    distributions on a short inference window).

    Where it is used
    ----------------
    - Created and updated automatically on `DiscreteTimeSeries.feature_spec`.
    - Saved and loaded alongside forecaster weights in `ProbabilisticForecaster._save_base_context`
      and `_load_base_context` (`feature_spec.json`).
    - Invoked by `DiscreteTimeSeries.transform`, `ProbabilisticForecaster.transform`, and
      `ProbabilisticForecaster.predict_from_raw`.
    """
    ts_id_cols: list[str]
    period_col: str
    var_col: str
    to_datetime: bool = False
    default_value: int = 0
    lags: list[int] = field(default_factory=lambda: [1, 7, 14])
    rolling_windows: list[int] = field(default_factory=lambda: [7, 28])
    num_future_targets: int = 7
    include_std_dev: bool = False
    include_zero_freq: bool = False
    include_trend_features: bool = False
    apply_log_transformation: bool = True
    use_best_fit_feature: bool = False
    use_one_hot_encoding: bool = True
    trim_leading_zeros: bool = False
    calendar_specs: list[CalendarFeatureSpec] = field(default_factory=list)
    external_specs: list[ExternalFeatureSpec] = field(default_factory=list)
    block_specs: list[dict[str, Any]] = field(default_factory=list)
    feature_cols: list[str] = field(default_factory=list)
    categorical_feature_cols: list[str] = field(default_factory=list)
    target_cols: list[str] = field(default_factory=list)
    future_lead_horizon_map: dict[str, int] = field(default_factory=dict)
    target_horizon_map: dict[str, int] = field(default_factory=dict)
    freq: str = "D"
    stockout_col: str | None = None
    in_stock_col: str | None = None
    available_stock_col: str | None = None
    decensor_oos: bool | str = "auto"
    decensor_em_iters: int = 5
    decensor_targets: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Converts this specification into a JSON-serializable dictionary (replacing `NaN` defaults with `None`)."""
        d = asdict(self)
        if self.freq == "D":
            d.pop("freq", None)
        has_oos_cfg = (
            self.stockout_col is not None
            or self.in_stock_col is not None
            or self.available_stock_col is not None
            or self.decensor_oos != "auto"
        )
        if not has_oos_cfg:
            for k in (
                "stockout_col",
                "in_stock_col",
                "available_stock_col",
                "decensor_oos",
                "decensor_em_iters",
                "decensor_targets",
            ):
                d.pop(k, None)
        for ext in d.get("external_specs", []):
            val = ext.get("default_value")
            if isinstance(val, float) and np.isnan(val):
                ext["default_value"] = None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeSeriesFeatureSpec":
        """Reconstructs a `TimeSeriesFeatureSpec` from a dictionary parsed from JSON."""
        cal_specs = [CalendarFeatureSpec(**c) for c in data.get("calendar_specs", [])]
        ext_specs = []
        for e in data.get("external_specs", []):
            e_copy = dict(e)
            if e_copy.get("default_value") is None:
                e_copy["default_value"] = np.nan
            ext_specs.append(ExternalFeatureSpec(**e_copy))
        raw_decensor = data.get("decensor_oos", "auto")
        if isinstance(raw_decensor, bool):
            decensor_val: bool | str = raw_decensor
        elif raw_decensor is None:
            decensor_val = False
        else:
            decensor_val = str(raw_decensor)
        return cls(
            ts_id_cols=list(data["ts_id_cols"]),
            period_col=str(data["period_col"]),
            var_col=str(data["var_col"]),
            to_datetime=bool(data.get("to_datetime", False)),
            default_value=int(data.get("default_value", 0)),
            lags=[int(x) for x in data.get("lags", [1, 7, 14])],
            rolling_windows=[int(x) for x in data.get("rolling_windows", [7, 28])],
            num_future_targets=int(data.get("num_future_targets", 7)),
            include_std_dev=bool(data.get("include_std_dev", False)),
            include_zero_freq=bool(data.get("include_zero_freq", False)),
            include_trend_features=bool(data.get("include_trend_features", False)),
            apply_log_transformation=bool(data.get("apply_log_transformation", True)),
            use_best_fit_feature=bool(data.get("use_best_fit_feature", False)),
            use_one_hot_encoding=bool(data.get("use_one_hot_encoding", True)),
            trim_leading_zeros=bool(data.get("trim_leading_zeros", False)),
            calendar_specs=cal_specs,
            external_specs=ext_specs,
            block_specs=[dict(b) for b in data.get("block_specs", [])],
            feature_cols=list(data.get("feature_cols", [])),
            categorical_feature_cols=list(data.get("categorical_feature_cols", [])),
            target_cols=list(data.get("target_cols", [])),
            future_lead_horizon_map={str(k): int(v) for k, v in data.get("future_lead_horizon_map", {}).items()},
            target_horizon_map={str(k): int(v) for k, v in data.get("target_horizon_map", {}).items()},
            freq=parse_time_granularity(data.get("freq", "D")).freq,
            stockout_col=data.get("stockout_col"),
            in_stock_col=data.get("in_stock_col"),
            available_stock_col=data.get("available_stock_col"),
            decensor_oos=decensor_val,
            decensor_em_iters=int(data.get("decensor_em_iters", 5)),
            decensor_targets=bool(data.get("decensor_targets", True)),
        )

    def save(self, path: str | Path) -> None:
        """Writes this feature specification to a JSON file at `path`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "TimeSeriesFeatureSpec":
        """Loads a `TimeSeriesFeatureSpec` from a JSON file at `path`."""
        with open(Path(path), encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def get_features_for_horizon(
        self,
        target_col: str,
        restrict_future_leads: bool = False,
        exclude_cols: set[str] | None = None,
    ) -> list[str]:
        """
        Returns the numerical feature list for a specific forecast horizon `target_t_plus_<h>`.

        What it does
        ------------
        Filters `self.feature_cols` to exclude any columns in `exclude_cols`.
        - For columns registered in `self.target_horizon_map` (via `align_to_target_horizon=True`),
          includes the column if and only if its target offset equals `h`.
        - When `restrict_future_leads=True`, also excludes any future-known lead covariate
          in `self.future_lead_horizon_map` whose future offset `k` exceeds `h`.
        """
        excl = exclude_cols or set()
        if not self.target_horizon_map and (not restrict_future_leads or not self.future_lead_horizon_map):
            return [c for c in self.feature_cols if c not in excl]
        h = int(target_col.rsplit("_", 1)[-1])
        out: list[str] = []
        for c in self.feature_cols:
            if c in excl:
                continue
            if self.target_horizon_map and c in self.target_horizon_map:
                if self.target_horizon_map[c] != h:
                    continue
            elif restrict_future_leads and self.future_lead_horizon_map:
                if self.future_lead_horizon_map.get(c, 0) > h:
                    continue
            out.append(c)
        return out

    def get_cat_features_for_horizon(
        self,
        target_col: str,
        restrict_future_leads: bool = False,
        exclude_cols: set[str] | None = None,
        extra_cat_cols: list[str] | None = None,
    ) -> list[str]:
        """
        Returns the categorical feature list for a specific forecast horizon `target_t_plus_<h>`.
        """
        excl = exclude_cols or set()
        base_cats = list(dict.fromkeys(list(self.categorical_feature_cols) + list(extra_cat_cols or [])))
        if not self.target_horizon_map and (not restrict_future_leads or not self.future_lead_horizon_map):
            return [c for c in base_cats if c not in excl]
        h = int(target_col.rsplit("_", 1)[-1])
        out: list[str] = []
        for c in base_cats:
            if c in excl:
                continue
            if self.target_horizon_map and c in self.target_horizon_map:
                if self.target_horizon_map[c] != h:
                    continue
            elif restrict_future_leads and self.future_lead_horizon_map:
                if self.future_lead_horizon_map.get(c, 0) > h:
                    continue
            out.append(c)
        return out

    def transform(
        self,
        sales_df: pd.DataFrame,
        series_metadata: pd.DataFrame | None = None,
        calendar_df: pd.DataFrame | None = None,
        external_features: dict[str, pd.DataFrame] | pd.DataFrame | None = None,
        period: Any = None,
        num_test_periods: int = 0,
        num_test_days: int | None = None,
    ) -> pd.DataFrame:
        """
        Reconstructs the engineered feature panel on a new `sales_df` using this specification
        and pre-fitted `series_metadata` (without re-estimating training distributions).
        """
        from opti_stock.time_series.panel import DiscreteTimeSeries

        ts_new = DiscreteTimeSeries(
            sales_df,
            ts_id_cols=self.ts_id_cols,
            period_col=self.period_col,
            var_col=self.var_col,
            to_datetime=self.to_datetime,
            default_value=self.default_value,
            lags=tuple(self.lags),
            rolling_windows=tuple(self.rolling_windows),
            num_future_targets=self.num_future_targets,
            num_test_periods=num_test_periods,
            include_std_dev=self.include_std_dev,
            include_zero_freq=self.include_zero_freq,
            include_trend_features=self.include_trend_features,
            use_best_fit_feature=self.use_best_fit_feature,
            use_one_hot_encoding=self.use_one_hot_encoding,
            downsample_zeros_frac=None,
            fit_historical_distributions=False,
            trim_leading_zeros=self.trim_leading_zeros,
            pretrained_series_metadata=series_metadata,
            freq=self.freq,
            num_test_days=num_test_days,
            stockout_col=self.stockout_col,
            in_stock_col=self.in_stock_col,
            available_stock_col=self.available_stock_col,
            decensor_oos=self.decensor_oos,
            decensor_em_iters=self.decensor_em_iters,
            decensor_targets=self.decensor_targets,
        )
        if calendar_df is not None:
            for cal_spec in self.calendar_specs:
                ts_new.add_calendar_features(
                    calendar_df,
                    day_of_week_col=cal_spec.day_of_week_col,
                    use_week_end_feature=cal_spec.use_week_end_feature,
                    use_day_of_week_features=cal_spec.use_day_of_week_features,
                    weekend_values=set(cal_spec.weekend_values) if cal_spec.weekend_values is not None else None,
                    future_horizons=tuple(cal_spec.future_horizons) if cal_spec.future_horizons is not None else None,
                )
        for ext_spec in self.external_specs:
            src_df = None
            if isinstance(external_features, dict) and ext_spec.feature_name in external_features:
                src_df = external_features[ext_spec.feature_name]
            elif isinstance(external_features, pd.DataFrame) and ext_spec.feature_name in external_features.columns:
                src_df = external_features
            elif calendar_df is not None and ext_spec.feature_name in calendar_df.columns:
                src_df = calendar_df
            if src_df is not None:
                ts_new.add_feature(
                    src_df,
                    feature_name=ext_spec.feature_name,
                    join_on=ext_spec.join_on,
                    is_cat_feature=ext_spec.is_cat_feature,
                    default_value=ext_spec.default_value,
                    lags=tuple(ext_spec.lags) if ext_spec.lags is not None else None,
                    rolling_windows=tuple(ext_spec.rolling_windows) if ext_spec.rolling_windows is not None else None,
                    relative_rolling_windows=(
                        tuple(ext_spec.relative_rolling_windows)
                        if ext_spec.relative_rolling_windows is not None
                        else None
                    ),
                    align_to_target_horizon=bool(ext_spec.align_to_target_horizon),
                )
        if self.block_specs:
            from opti_stock.features.blocks import feature_block_from_config

            for block_cfg in self.block_specs:
                ts_new.add_feature_block(feature_block_from_config(block_cfg), calendar_df=calendar_df)
        # Support saved bundles created before `log_days_since_last_sale` -> `log_periods_since_last_sale`:
        if (
            "log_days_since_last_sale" in self.feature_cols
            and "log_days_since_last_sale" not in ts_new.df.columns
            and "log_periods_since_last_sale" in ts_new.df.columns
        ):
            ts_new.df["log_days_since_last_sale"] = ts_new.df["log_periods_since_last_sale"]
        # Ensure all expected training feature columns exist (e.g. missing one-hot dummy levels filled with 0):
        for col in self.feature_cols:
            if col not in ts_new.df.columns:
                ts_new.df[col] = 0
        for col in self.categorical_feature_cols:
            if col not in ts_new.df.columns:
                ts_new.df[col] = pd.Series(["unknown"] * len(ts_new.df), index=ts_new.df.index, dtype="category")
            elif not isinstance(ts_new.df[col].dtype, pd.CategoricalDtype):
                ts_new.df[col] = ts_new.df[col].astype("category")
        ts_new.feature_cols = list(self.feature_cols)
        ts_new.categorical_feature_cols = list(self.categorical_feature_cols)
        ts_new.target_horizon_map = dict(self.target_horizon_map)

        if period == "all":
            return ts_new.df.copy()
        return ts_new.get_inference_data(period=period)
