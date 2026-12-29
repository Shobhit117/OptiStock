"""Panel time-series builder and leak-free feature engineering (`DiscreteTimeSeries`)."""
from __future__ import annotations

import logging
import math
import time
from typing import Any, TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd
from pandas.core.groupby.generic import DataFrameGroupBy

from opti_stock.ddlt import DDLTCalculator
from opti_stock.distributions import probability_utils as prob
from opti_stock.distributions.discrete import DiscreteDistribution, compute_best_fit_distribution
from opti_stock.distributions.quantile import DEFAULT_QUANTILES
from opti_stock.time_granularity import TimeGranularity, parse_time_granularity
from opti_stock.time_series.feature_spec import (
    CalendarFeatureSpec,
    ExternalFeatureSpec,
    TimeSeriesFeatureSpec,
)
from opti_stock.time_series.regimes import (
    DEMAND_REGIME_CODES,
    DEMAND_REGIME_NAMES,
    SBC_ADI_THRESHOLD,
    SBC_CV2_THRESHOLD,
    classify_demand_regimes,
)

if TYPE_CHECKING:
    from opti_stock.models.catboost_quantile import CatBoostQuantileModel
    from opti_stock.models.xgboost_quantile import XGBoostQuantileModel

logger = logging.getLogger(__name__)


class DiscreteTimeSeries:
    """
    Panel time-series builder and feature engineering pipeline for discrete demand.

    What it does
    ------------
    Given a raw demand DataFrame `df` with series identifiers `ts_id_cols`, timestamp/day
    index `period_col`, and demand column `var_col`, constructs a balanced panel and
    engineers lag, rolling, target, and series-metadata columns:

    1. **Cross-Join Panel Balancing**: Builds the full Cartesian product of unique
       `ts_id_cols` and sorted unique `periods`, filling missing `(series, period)` pairs
       with `default_value` (typically `0`).
    2. **Pre-Launch Zero Trimming** (optional, `trim_leading_zeros=True`): Drops leading
       zero-demand rows before each series' first positive demand observation so pre-launch
       structural zeros do not bias mean/variance or autoregressive features.
    3. **Train / Test Split Flagging**: Marks the last `num_test_periods` periods with
       `is_test = 1` (backtesting mode) or sets `is_test = 0` everywhere when
       `num_test_periods = 0` (production mode). `num_test_days` is accepted as a
       backward-compatible keyword alias.
    4. **Leak-Free Series Metadata**: Computes per-series `overdispersion` (`var > mean`
       on training rows) and optionally fits historical method-of-moments fallback
       distributions (`best_fit`, `distr_param_0..2`) strictly on training rows (`is_test == 0`).
       When transforming new data at inference time, attaches `pretrained_series_metadata`
       from training instead of re-estimating.
    5. **Autoregressive & Rolling Features**: Computes `lag_<k>` and 1-step-shifted rolling
       statistics (`rolling_mean_<w>`, `rolling_std_<w>`) with `np.log1p` scaling.
    6. **Multi-Horizon Targets**: Creates `target_t_plus_0, ..., target_t_plus_{H-1}` and
       masks out any target on a training row (`is_test == 0`) whose future realization
       date `t + i` falls inside the test window (`is_test == 1`).
    7. **All-Zero Row Downsampling** (optional, `downsample_zeros_frac`): Randomly subsamples
       training rows where all features and targets are zero to speed up model fitting on
       intermittent retail panels.

    Where it is used
    ----------------
    Instantiated directly by users and pipelines (`scripts/run_m5_pipeline.py`) and
    internally by `TimeSeriesFeatureSpec.transform`.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        ts_id_cols: list[str],
        period_col: str,
        var_col: str,
        to_datetime: bool = False,
        default_value: int = 0,
        lags: tuple[int, ...] = (1, 7, 14),
        rolling_windows: tuple[int, ...] = (7, 28),
        num_future_targets: int = 7,
        num_test_periods: int = 1,
        include_std_dev: bool = False,
        include_zero_freq: bool = False,
        include_trend_features: bool = False,
        use_best_fit_feature: bool = False,
        use_one_hot_encoding: bool = True,
        downsample_zeros_frac: float | None = 0.1,
        fit_historical_distributions: bool = True,
        trim_leading_zeros: bool = False,
        pretrained_series_metadata: pd.DataFrame | None = None,
        freq: str | TimeGranularity = "D",
        num_test_days: int | None = None,
        complete_periods: bool | None = None,
        stockout_col: str | None = None,
        in_stock_col: str | None = None,
        available_stock_col: str | None = None,
        decensor_oos: bool | str = "auto",
        decensor_em_iters: int = 5,
        decensor_targets: bool = True,
    ):
        t0 = time.perf_counter()
        self.granularity: TimeGranularity = parse_time_granularity(freq)
        self.freq: str = self.granularity.freq
        self.ts_id_cols = list(ts_id_cols)
        self.var_col = var_col
        self.period_col = period_col
        self.num_future_targets = num_future_targets
        eff_test = int(num_test_days) if num_test_days is not None else (num_test_periods or 0)
        self.num_test_periods = eff_test
        self.num_test_days = eff_test
        self.downsample_zeros_frac = downsample_zeros_frac
        self.trim_leading_zeros = bool(trim_leading_zeros)
        self.stockout_col = stockout_col
        self.in_stock_col = in_stock_col
        self.available_stock_col = available_stock_col
        self.decensor_oos = decensor_oos
        self.decensor_em_iters = max(0, int(decensor_em_iters))
        self.decensor_targets = bool(decensor_targets)

        is_transform_replay = pretrained_series_metadata is not None and not pretrained_series_metadata.empty
        configured_oos_cols = [
            c for c in (stockout_col, in_stock_col, available_stock_col) if c is not None
        ]
        present_oos_cols: list[str] = []
        for c in configured_oos_cols:
            if c in df.columns:
                present_oos_cols.append(c)
            elif not is_transform_replay:
                raise KeyError(
                    f"Censoring column '{c}' was specified on DiscreteTimeSeries but is not in df.columns."
                )

        decensor_flag = self._resolve_decensor_flag(decensor_oos, bool(present_oos_cols), bool(configured_oos_cols), is_transform_replay)
        self.oos_decensoring_active_: bool = decensor_flag

        base_cols = list(dict.fromkeys(self.ts_id_cols + [period_col, var_col] + present_oos_cols))
        self.df = df[base_cols].copy()
        for col in self.ts_id_cols:
            self.df[col] = self.df[col].astype("category")
        if to_datetime:
            self.df[period_col] = pd.to_datetime(self.df[period_col])
        self.start_period = self.df[period_col].min()
        self.end_period = self.df[period_col].max()
        use_complete = (not self.granularity.is_daily) if complete_periods is None else bool(complete_periods)
        if use_complete:
            self.periods = self.granularity.build_complete_periods(self.df[period_col])
            self.num_periods = len(self.periods)
            self.df[period_col] = pd.Categorical(self.df[period_col], categories=self.periods, ordered=True)
        else:
            self.periods = sorted(self.df[period_col].unique())
            self.num_periods = len(self.periods)
            self.df[period_col] = self.df[period_col].astype("category")
        self.feature_cols: list[str] = []
        self.target_cols: list[str] = []
        self.categorical_feature_cols: list[str] = []
        self.future_lead_horizon_map: dict[str, int] = {}
        self.target_horizon_map: dict[str, int] = {}
        self.test_start_period = None
        self.use_one_hot_encoding = use_one_hot_encoding
        self.series_metadata: pd.DataFrame = pd.DataFrame()
        self.feature_spec = TimeSeriesFeatureSpec(
            ts_id_cols=list(self.ts_id_cols),
            period_col=period_col,
            var_col=var_col,
            to_datetime=to_datetime,
            default_value=default_value,
            lags=list(lags),
            rolling_windows=list(rolling_windows),
            num_future_targets=num_future_targets,
            include_std_dev=include_std_dev,
            include_zero_freq=include_zero_freq,
            include_trend_features=include_trend_features,
            apply_log_transformation=True,
            use_best_fit_feature=use_best_fit_feature,
            use_one_hot_encoding=use_one_hot_encoding,
            trim_leading_zeros=self.trim_leading_zeros,
            freq=self.freq,
            stockout_col=self.stockout_col,
            in_stock_col=self.in_stock_col,
            available_stock_col=self.available_stock_col,
            decensor_oos=self.decensor_oos,
            decensor_em_iters=self.decensor_em_iters,
            decensor_targets=self.decensor_targets,
        )
        self.logger = logger

        # Step 1: Compute all ts_id x period combinations to form a complete balanced grid:
        unique_ts_id = self.df[self.ts_id_cols].drop_duplicates()
        self.num_ts = len(unique_ts_id)
        self.logger.info(
            "Building panel for %d series across %d periods (%s to %s)...",
            self.num_ts,
            self.num_periods,
            self.start_period,
            self.end_period,
        )
        unique_ts_id_period = pd.merge(
            unique_ts_id, pd.DataFrame({period_col: self.periods}), how="cross"
        )
        right_df = self.df
        period_categories = self.df[period_col].cat.categories
        if pd.api.types.is_datetime64_any_dtype(period_categories.dtype):
            # Pandas refuses to merge datetime64 keys with categorical keys: merge on the plain datetime values.
            right_df = self.df.assign(**{period_col: self.df[period_col].astype(period_categories.dtype)})
            unique_ts_id_period[period_col] = unique_ts_id_period[period_col].astype(period_categories.dtype)
        elif use_complete:
            unique_ts_id_period[period_col] = pd.Categorical(
                unique_ts_id_period[period_col], categories=period_categories, ordered=True
            )
        self.df = (
            pd.merge(unique_ts_id_period, right_df, on=self.ts_id_cols + [period_col], how="left")
            .fillna({var_col: default_value})
            .sort_values(by=self.ts_id_cols + [period_col], ignore_index=True)
        )

        # Build binary right-censoring indicator if censoring columns are present (missing grid rows = uncensored):
        if present_oos_cols:
            cens_mask = self._compute_censoring_mask(self.df, present_oos_cols)
            self.df = self.df.drop(columns=[c for c in present_oos_cols if c not in (self.ts_id_cols + [period_col, var_col])])
            if self.oos_decensoring_active_:
                self.df["is_censored"] = cens_mask.astype(np.int8)
        elif self.oos_decensoring_active_:
            self.df["is_censored"] = np.zeros(len(self.df), dtype=np.int8)

        # Retain lightweight balanced raw panel before pre-launch trimming, lag warm-up dropping,
        # or zero-row downsampling so EmpiricalQuantileForecaster, feature blocks, and WSPL have full history:
        raw_keep = self.ts_id_cols + [period_col, var_col]
        if self.oos_decensoring_active_ and "is_censored" in self.df.columns:
            raw_keep = raw_keep + ["is_censored"]
        self.raw_df: pd.DataFrame = self.df[raw_keep].copy()

        # Step 2: Optionally drop pre-launch leading zeros for each series:
        if self.trim_leading_zeros:
            self._trim_pre_launch_zeros()

        # Step 3: Flag test periods, fit/attach series metadata, and optionally de-censor OOS observations:
        self._add_test_flag(self.num_test_periods)
        if pretrained_series_metadata is not None and not pretrained_series_metadata.empty:
            self._attach_pretrained_series_metadata(
                pretrained_series_metadata, use_best_fit_feature, use_one_hot_encoding
            )
            if self.oos_decensoring_active_:
                self._apply_oos_decensoring()
        else:
            if self.oos_decensoring_active_:
                # When OOS de-censoring is enabled, fit parametric distributions FIRST (using right-censored EM
                # strictly on training periods), de-censor the series, and then classify SBC demand regimes on
                # the de-censored training series so stockout zeros do not misclassify smooth sellers as intermittent:
                self._fit_distributions(None, use_best_fit_feature, use_one_hot_encoding)
                self._apply_oos_decensoring()
                self._add_overdispersion_flag(None)
            else:
                self._add_overdispersion_flag(None)
                if fit_historical_distributions or use_best_fit_feature:
                    self._fit_distributions(None, use_best_fit_feature, use_one_hot_encoding)
            self._extract_series_metadata()

        # Step 4: Engineer lags, rolling windows, and multi-horizon targets:
        self._engineer_features(
            lags,
            rolling_windows,
            num_future_targets,
            include_std_dev,
            include_zero_freq=include_zero_freq,
            include_trend_features=include_trend_features,
        )
        self._sync_feature_spec()
        self.logger.info(
            "Panel ready in %.2fs: %d rows, %d numerical features, %d categorical features, %d target horizons",
            time.perf_counter() - t0,
            len(self.df),
            len(self.feature_cols),
            len(self.categorical_feature_cols),
            len(self.target_cols),
        )

    @staticmethod
    def _resolve_decensor_flag(
        decensor_oos: bool | str | None,
        has_present_cols: bool,
        has_configured_cols: bool,
        is_transform_replay: bool,
    ) -> bool:
        """Resolve ``decensor_oos`` (`'auto'`, `True`/`'best_fit'`, or `False`/`'none'`) into a boolean."""
        if decensor_oos is None or decensor_oos is False:
            return False
        if decensor_oos is True:
            if not has_present_cols and not is_transform_replay:
                raise ValueError(
                    "decensor_oos=True requires at least one of 'stockout_col', 'in_stock_col', or 'available_stock_col'."
                )
            return has_present_cols
        mode = str(decensor_oos).strip().lower()
        if mode in ("none", "false", "off", "0"):
            return False
        if mode == "auto":
            return has_present_cols
        if mode in ("best_fit", "true", "em", "parametric"):
            if not has_present_cols and not has_configured_cols and not is_transform_replay:
                raise ValueError(
                    f"decensor_oos={decensor_oos!r} requires at least one of 'stockout_col', "
                    "'in_stock_col', or 'available_stock_col'."
                )
            return has_present_cols
        raise ValueError(
            f"Invalid decensor_oos={decensor_oos!r}. Expected 'auto', 'best_fit' (or True), or 'none' (or False)."
        )

    def _compute_censoring_mask(self, frame: pd.DataFrame, present_cols: list[str]) -> np.ndarray:
        """
        Compute a boolean array indicating right-censored / out-of-stock observations on ``frame``:
        - ``stockout_col``: non-zero / ``True`` -> censored (``NaN`` -> uncensored)
        - ``in_stock_col``: ``0`` / ``False`` -> censored (``NaN`` -> uncensored)
        - ``available_stock_col``: ``frame[var_col] >= frame[available_stock_col]`` when finite -> censored
        """
        n = len(frame)
        cens = np.zeros(n, dtype=bool)
        if self.stockout_col is not None and self.stockout_col in present_cols:
            s_raw = frame[self.stockout_col]
            if s_raw.dtype == bool:
                cens |= s_raw.to_numpy(dtype=bool)
            else:
                s_num = pd.to_numeric(s_raw, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                cens |= s_num > 0.0
        if self.in_stock_col is not None and self.in_stock_col in present_cols:
            in_raw = frame[self.in_stock_col]
            if in_raw.dtype == bool:
                cens |= ~in_raw.to_numpy(dtype=bool)
            else:
                in_num = pd.to_numeric(in_raw, errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
                cens |= in_num <= 0.0
        if self.available_stock_col is not None and self.available_stock_col in present_cols:
            avail = pd.to_numeric(frame[self.available_stock_col], errors="coerce").to_numpy(dtype=np.float64)
            sales = pd.to_numeric(frame[self.var_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            cens |= np.isfinite(avail) & (sales >= avail)
        return cens

    def _apply_oos_decensoring(self) -> None:
        """
        Causally de-censors right-censored demand observations via ``E[D | D >= c]`` under each
        series' training-fitted ``best_fit`` parametric distribution using the parallel Numba
        kernel :func:`opti_stock.distributions.probability_utils.decensor_panel_numba`.

        Stores:
        - ``self.df[f"{var_col}_raw"]``: untouched observed sales
        - ``self.df[f"{var_col}_decensored"]``: de-censored demand ``E[D | D >= c]`` on censored rows
        - ``self.df[var_col]``: de-censored demand on training rows (when ``decensor_targets=True``)
          and untouched observed sales on test rows (``is_test == 1``)
        - ``self.raw_df[f"{var_col}_decensored"]``: de-censored full-history series for feature blocks
          and empirical baselines while leaving ``self.raw_df[var_col]`` untouched.
        """
        if "best_fit" not in self.df.columns or "is_censored" not in self.df.columns:
            return
        t0 = time.perf_counter()
        raw_col = f"{self.var_col}_raw"
        dec_col = f"{self.var_col}_decensored"
        if raw_col not in self.df.columns:
            self.df[raw_col] = self.df[self.var_col].to_numpy(copy=True)

        # Build compact per-series distribution table from unique series on self.df:
        dedup_mask = ~self.df.duplicated(subset=self.ts_id_cols)
        meta_cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
        present_mcols = [c for c in meta_cols if c in self.df.columns]
        series_table = self.df.loc[dedup_mask, self.ts_id_cols + present_mcols].reset_index(drop=True)
        n_series = len(series_table)
        if n_series == 0:
            self.df[dec_col] = self.df[raw_col].to_numpy(dtype=np.float64, copy=True)
            return

        bf_strs = series_table["best_fit"].astype(str).to_numpy()
        series_dids = np.array([prob.DISTR_NAME_TO_ID.get(s, -1) for s in bf_strs], dtype=np.int64)
        series_params = np.zeros((n_series, 4), dtype=np.float64)
        for j, pcol in enumerate(("distr_param_0", "distr_param_1", "distr_param_2")):
            if pcol in series_table.columns:
                vals = pd.to_numeric(series_table[pcol], errors="coerce").to_numpy(dtype=np.float64)
                series_params[:, j] = np.nan_to_num(vals, nan=0.0)

        # Map self.df rows -> [0 .. n_series - 1]:
        if len(self.ts_id_cols) == 1:
            id_col = self.ts_id_cols[0]
            key_index = pd.Index(series_table[id_col])
            df_sidx = key_index.get_indexer(self.df[id_col]).astype(np.int64)
        else:
            key_index = pd.MultiIndex.from_frame(series_table[self.ts_id_cols])
            df_sidx = key_index.get_indexer(pd.MultiIndex.from_frame(self.df[self.ts_id_cols])).astype(np.int64)

        y_obs = self.df[raw_col].to_numpy(dtype=np.float64, copy=False)
        cens_u8 = self.df["is_censored"].to_numpy(dtype=np.uint8, copy=False)
        dec_vals = prob.decensor_panel_numba(y_obs, cens_u8, df_sidx, series_dids, series_params)
        self.df[dec_col] = dec_vals

        if self.decensor_targets:
            is_test_arr = self.df["is_test"].to_numpy(dtype=np.int64, copy=False)
            self.df[self.var_col] = np.where(is_test_arr == 0, dec_vals, y_obs)

        # Also attach `<var_col>_decensored` onto `self.raw_df` (leaving `self.raw_df[var_col]` untouched):
        if hasattr(self, "raw_df") and not self.raw_df.empty and "is_censored" in self.raw_df.columns:
            if len(self.ts_id_cols) == 1:
                id_col = self.ts_id_cols[0]
                raw_sidx = key_index.get_indexer(self.raw_df[id_col]).astype(np.int64)
            else:
                raw_sidx = key_index.get_indexer(pd.MultiIndex.from_frame(self.raw_df[self.ts_id_cols])).astype(np.int64)
            raw_y = self.raw_df[self.var_col].to_numpy(dtype=np.float64, copy=False)
            raw_cens = self.raw_df["is_censored"].to_numpy(dtype=np.uint8, copy=False)
            self.raw_df[dec_col] = prob.decensor_panel_numba(
                raw_y, raw_cens, raw_sidx, series_dids, series_params
            )

        n_cens_rows = int(cens_u8.sum())
        self.logger.info(
            "OOS de-censoring completed in %.3fs (%d/%d rows censored, %.2f%%)",
            time.perf_counter() - t0,
            n_cens_rows,
            len(cens_u8),
            (100.0 * n_cens_rows / max(len(cens_u8), 1)),
        )

    def _trim_pre_launch_zeros(self):
        """
        Removes leading zero-demand periods prior to each series' first active (`> 0` or censored OOS) period.

        Why it is needed
        ----------------
        In retail datasets (such as M5), many items are launched mid-way through the multi-year
        calendar. Prior to launch, their recorded sales are `0` for hundreds of consecutive days.
        Including pre-launch zeros artificially inflates zero-mass and depresses rolling means
        and parametric distribution fits. If a series is `0` across the entire history, all rows
        for that series are retained so the series is not dropped from the panel.
        """
        self.df = self.df.sort_values(by=self.ts_id_cols + [self.period_col])
        is_active = self.df[self.var_col] > 0
        if "is_censored" in self.df.columns:
            is_active = is_active | (self.df["is_censored"] > 0)
        active = is_active.astype(int)
        cum_active = active.groupby([self.df[c] for c in self.ts_id_cols], observed=True).cumsum()
        # Keep rows from the first positive observation onward; if a series is all-zero, keep all rows:
        has_any_positive = active.groupby([self.df[c] for c in self.ts_id_cols], observed=True).transform("max") > 0
        self.df = self.df[(cum_active > 0) | (~has_any_positive)].copy()

    def _extract_series_metadata(self):
        """
        Extracts one row per series containing static training metadata (`overdispersion`,
        `positive_overdispersion`, `velocity_tier`, `demand_regime`, `demand_regime_name`,
        `adi`, `cv2`, `zero_rate`, `best_fit`, `distr_param_0..2`) into `self.series_metadata`.

        Why it is needed
        ----------------
        Persisting `self.series_metadata` allows `TimeSeriesFeatureSpec.transform` and
        `ProbabilisticForecaster` to attach training-time overdispersion flags, velocity/intermittency
        tiers, and fallback distribution parameters to new inference data without re-fitting on test periods.
        """
        meta_cols = list(self.ts_id_cols)
        for c in (
            "overdispersion",
            "positive_overdispersion",
            "velocity_tier",
            "demand_regime",
            "demand_regime_name",
            "adi",
            "cv2",
            "zero_rate",
            "best_fit",
            "distr_param_0",
            "distr_param_1",
            "distr_param_2",
        ):
            if c in self.df.columns:
                meta_cols.append(c)
        self.series_metadata = self.df[meta_cols].drop_duplicates(subset=self.ts_id_cols).reset_index(drop=True)

    def _attach_pretrained_series_metadata(
        self,
        pretrained_meta: pd.DataFrame,
        use_best_fit_feature: bool,
        one_hot: bool,
    ):
        """
        Merges pre-fitted `series_metadata` from training onto `self.df` during `transform()`.

        Why it is needed
        ----------------
        Ensures that at inference time every series uses the exact same `overdispersion`,
        `positive_overdispersion`, `velocity_tier`, `demand_regime` routing and `best_fit`
        fallback parameters learned during training.
        """
        meta = pretrained_meta.copy()
        for col in self.ts_id_cols:
            if col in meta.columns and col in self.df.columns:
                meta[col] = meta[col].astype(self.df[col].dtype)
        meta_cols = [
            c
            for c in (
                "overdispersion",
                "positive_overdispersion",
                "velocity_tier",
                "demand_regime",
                "demand_regime_name",
                "adi",
                "cv2",
                "zero_rate",
                "best_fit",
                "distr_param_0",
                "distr_param_1",
                "distr_param_2",
            )
            if c in meta.columns
        ]
        self.df = pd.merge(
            self.df,
            meta[self.ts_id_cols + meta_cols].drop_duplicates(subset=self.ts_id_cols),
            on=self.ts_id_cols,
            how="left",
        )
        for int_meta_col in ("overdispersion", "positive_overdispersion", "velocity_tier", "demand_regime"):
            if int_meta_col in self.df.columns:
                self.df[int_meta_col] = self.df[int_meta_col].fillna(0).astype(int)
        if "demand_regime_name" in self.df.columns:
            self.df["demand_regime_name"] = (
                self.df["demand_regime_name"].astype(str).replace({"nan": "intermittent", "None": "intermittent"}).astype("category")
            )
        if "best_fit" in self.df.columns:
            self.df["best_fit"] = self.df["best_fit"].astype("category")
            if use_best_fit_feature:
                if one_hot:
                    dummies = pd.get_dummies(
                        self.df["best_fit"], prefix="best_fit", dtype=int, drop_first=True
                    )
                    self.df = pd.concat([self.df, dummies], axis=1)
                    self.feature_cols.extend([col for col in self.df.columns if col.startswith("best_fit_")])
                else:
                    self.categorical_feature_cols.append("best_fit")
        self.series_metadata = meta.copy()

    def _sync_feature_spec(self):
        """Synchronizes `self.feature_spec` lists with the current panel feature and target columns."""
        self.feature_spec.feature_cols = list(self.feature_cols)
        self.feature_spec.categorical_feature_cols = list(self.categorical_feature_cols)
        self.feature_spec.target_cols = list(self.target_cols)
        self.feature_spec.future_lead_horizon_map = dict(self.future_lead_horizon_map)
        self.feature_spec.target_horizon_map = dict(self.target_horizon_map)

    def _add_test_flag(self, num_test_periods: int):
        """
        Adds the binary `is_test` indicator column to `self.df`.

        What it does
        ------------
        - When `num_test_periods > 0` (backtesting mode): sets `self.test_start_period` to the
          `num_test_periods`-th period from the end of `self.periods` and marks rows with
          `period >= test_start_period` as `is_test = 1` (else `0`).
        - When `num_test_periods == 0` (production mode): sets `self.test_start_period = None`
          and marks all rows as `is_test = 0` so the entire observed history is available
          for training.
        """
        if num_test_periods is not None and num_test_periods > 0:
            self.test_start_period = self.periods[-num_test_periods]
            self.df["is_test"] = np.where(self.df[self.period_col] >= self.test_start_period, 1, 0)
        else:
            # Production mode: all observed periods are training history
            self.test_start_period = None
            self.df["is_test"] = 0

    def get_inference_data(self, period: Any = None) -> pd.DataFrame:
        """
        Returns the subset of rows in `self.df` to generate forecasts for:
        - If `period` is a scalar or collection of periods, returns rows matching `period`.
        - In backtesting mode (`num_test_periods > 0`), returns rows with `is_test == 1`.
        - In production mode (`num_test_periods == 0`), returns rows at the latest observed
          period (`self.end_period`) so future demand `t, ..., t+H-1` can be predicted.

        Where it is used
        ----------------
        Called by `ProbabilisticForecaster._resolve_inference_inputs` and
        `TimeSeriesFeatureSpec.transform`.
        """
        if period is not None:
            if isinstance(period, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
                return self.df[self.df[self.period_col].isin(list(period))].copy()
            return self.df[self.df[self.period_col] == period].copy()
        if self.test_start_period is not None:
            return self.df[self.df["is_test"] == 1].copy()
        return self.df[self.df[self.period_col] == self.end_period].copy()

    def get_features_for_horizon(
        self,
        target_col: str,
        restrict_future_leads: bool = False,
        exclude_cols: set[str] | None = None,
    ) -> list[str]:
        """Delegates to `self.feature_spec.get_features_for_horizon`."""
        return self.feature_spec.get_features_for_horizon(
            target_col, restrict_future_leads=restrict_future_leads, exclude_cols=exclude_cols
        )

    def get_cat_features_for_horizon(
        self,
        target_col: str,
        restrict_future_leads: bool = False,
        exclude_cols: set[str] | None = None,
        extra_cat_cols: list[str] | None = None,
    ) -> list[str]:
        """Delegates to `self.feature_spec.get_cat_features_for_horizon`."""
        return self.feature_spec.get_cat_features_for_horizon(
            target_col,
            restrict_future_leads=restrict_future_leads,
            exclude_cols=exclude_cols,
            extra_cat_cols=extra_cat_cols,
        )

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
        Applies this panel's learned feature specification and training `series_metadata`
        to a new `sales_df` for repeated inference without retraining.
        """
        return self.feature_spec.transform(
            sales_df=sales_df,
            series_metadata=self.series_metadata,
            calendar_df=calendar_df,
            external_features=external_features,
            period=period,
            num_test_periods=num_test_periods,
            num_test_days=num_test_days,
        )

    def _engineer_features(
        self,
        lags: tuple[int, ...],
        rolling_windows: tuple[int, ...],
        num_future_targets: int,
        include_std_dev: bool,
        apply_log_transformation: bool = True,
        include_zero_freq: bool = False,
        include_trend_features: bool = False,
    ):
        """
        Computes lag features, 1-step-shifted rolling window statistics, optional zero-frequency
        and momentum features, and multi-horizon target columns on `self.df`.

        How look-ahead leakage is prevented
        -----------------------------------
        1. **Autoregressive features**: Because `target_t_plus_0` is the demand on day `t`
           itself, all lags (`lag >= 1`), rolling windows (`shifted_var = shift(1)`), and
           zero-frequency / recency statistics strictly use observations up to day `t - 1`.
        2. **Cross-boundary targets**: For a training row at day `t` (`is_test == 0`), if
           future target `target_t_plus_i` (`i > 0`) lands on a day `t + i >= test_start_period`
           (`target_in_test == True`), that cell is masked to `NaN` so no model trained on
           `is_test == 0` rows can ever observe a test-window realization.
        """
        t0 = time.perf_counter()
        self.logger.info(
            "Engineering time-series features (lags=%s, rolling_windows=%s, include_std_dev=%s, zero_freq=%s, trend=%s, horizons=%d)...",
            lags,
            rolling_windows,
            include_std_dev,
            include_zero_freq,
            include_trend_features,
            num_future_targets,
        )
        feature_df = self.df.copy().sort_values(by=self.ts_id_cols + [self.period_col])
        grouped_df = feature_df.groupby(self.ts_id_cols, observed=True)
        demand_level_cols: list[str] = []
        dec_col = f"{self.var_col}_decensored"
        raw_col = f"{self.var_col}_raw"
        ar_source_col = dec_col if (self.oos_decensoring_active_ and dec_col in feature_df.columns) else self.var_col

        # Create Lag Features (log1p-transformed when apply_log_transformation=True):
        for lag in lags:
            col_name = f"lag_{lag}"
            shifted_val = grouped_df[ar_source_col].shift(lag)
            feature_df[col_name] = np.log1p(shifted_val) if apply_log_transformation else shifted_val
            self.feature_cols.append(col_name)
            demand_level_cols.append(col_name)

        # Create Rolling Window Features (vectorized Cython groupby rolling on 1-step-shifted series):
        shifted_var = grouped_df[ar_source_col].shift(1)
        group_keys = [feature_df[c] for c in self.ts_id_cols]
        is_zero_shifted = (shifted_var == 0).astype(np.float64) if include_zero_freq else None
        for window in rolling_windows:
            col_name = f"rolling_mean_{window}"
            roll_obj = shifted_var.groupby(group_keys, observed=True).rolling(window=window, min_periods=1)
            rmean = roll_obj.mean().reset_index(level=list(range(len(self.ts_id_cols))), drop=True)
            feature_df[col_name] = np.log1p(rmean) if apply_log_transformation else rmean
            self.feature_cols.append(col_name)
            demand_level_cols.append(col_name)

            if include_std_dev:
                col_name = f"rolling_std_{window}"
                rstd = (
                    roll_obj.std()
                    .reset_index(level=list(range(len(self.ts_id_cols))), drop=True)
                    .fillna(0.0)
                )
                feature_df[col_name] = np.log1p(rstd) if apply_log_transformation else rstd
                self.feature_cols.append(col_name)

            if include_zero_freq and is_zero_shifted is not None:
                z_col = f"zero_freq_{window}"
                z_roll = (
                    is_zero_shifted.groupby(group_keys, observed=True)
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(level=list(range(len(self.ts_id_cols))), drop=True)
                )
                feature_df[z_col] = z_roll
                self.feature_cols.append(z_col)

        if include_zero_freq:
            step_idx = grouped_df.cumcount().to_numpy(dtype=np.int64)
            s_vals = shifted_var.to_numpy(dtype=np.float64)
            last_sale_step = np.where(np.isfinite(s_vals) & (s_vals > 0.0), step_idx, 0)
            cummax_sale_step = (
                pd.Series(last_sale_step, index=feature_df.index)
                .groupby(group_keys, observed=True)
                .cummax()
                .to_numpy(dtype=np.int64)
            )
            periods_since = np.maximum(step_idx - cummax_sale_step, 0)
            feature_df["log_periods_since_last_sale"] = np.log1p(periods_since.astype(np.float64))
            self.feature_cols.append("log_periods_since_last_sale")

        if include_trend_features and len(rolling_windows) >= 2:
            w_sorted = sorted(set(int(w) for w in rolling_windows))
            for idx in range(len(w_sorted) - 1):
                w_short, w_long = w_sorted[idx], w_sorted[idx + 1]
                t_col = f"trend_{w_short}_vs_{w_long}"
                feature_df[t_col] = (
                    feature_df[f"rolling_mean_{w_short}"] - feature_df[f"rolling_mean_{w_long}"]
                )
                self.feature_cols.append(t_col)

        # Create Future Target Columns (target_t_plus_0 .. target_t_plus_{H-1}):
        # When OOS de-censoring is active with `decensor_targets=True`, training rows (`is_test == 0`)
        # use de-censored demand targets while test rows (`is_test == 1`) always retain raw observed actuals:
        self.target_cols = []
        train_target_src = (
            dec_col
            if (self.oos_decensoring_active_ and self.decensor_targets and dec_col in feature_df.columns)
            else (raw_col if raw_col in feature_df.columns else self.var_col)
        )
        test_target_src = raw_col if raw_col in feature_df.columns else self.var_col
        is_test_bool = feature_df["is_test"].to_numpy(dtype=np.int64, copy=False) == 1
        for i in range(0, num_future_targets):
            col_name = f"target_t_plus_{i}"
            shifted_train_tgt = grouped_df[train_target_src].shift(-i)
            if train_target_src == test_target_src:
                feature_df[col_name] = shifted_train_tgt
            else:
                shifted_test_tgt = grouped_df[test_target_src].shift(-i)
                feature_df[col_name] = np.where(is_test_bool, shifted_test_tgt, shifted_train_tgt)
            # Prevent training rows (is_test == 0) from seeing targets that fall into the test window:
            if self.test_start_period is not None and i > 0:
                target_in_test = grouped_df["is_test"].shift(-i) == 1
                feature_df.loc[(feature_df["is_test"] == 0) & target_in_test, col_name] = np.nan
            self.target_cols.append(col_name)

        # Remove warm-up rows at the start of each series where lag features are NaN:
        feature_df = feature_df[feature_df[self.feature_cols].isna().sum(axis=1) == 0]

        # Optionally downsample rows where both demand level features and targets are all 0s in training data,
        # attaching reciprocal importance weights w_i = 1 / downsample_zeros_frac so MLE & MultiQuantile
        # loss functions remain unbiased on the true population scale:
        if self.downsample_zeros_frac is not None and 0.0 < self.downsample_zeros_frac < 1.0:
            rows_before = len(feature_df)
            check_cols = demand_level_cols if demand_level_cols else self.feature_cols
            mask = (feature_df[check_cols].sum(axis=1) == 0) & (
                feature_df[self.target_cols].fillna(0).sum(axis=1) == 0
            )
            if self.test_start_period is not None:
                mask = mask & (feature_df[self.period_col] < self.test_start_period)
            else:
                # In production mode, always keep the latest period intact for inference
                mask = mask & (feature_df[self.period_col] != self.end_period)
            zero_rows = feature_df[mask].sample(frac=self.downsample_zeros_frac, random_state=42).copy()
            non_zero_rows = feature_df[~mask].copy()
            zero_rows["sample_weight"] = 1.0 / float(self.downsample_zeros_frac)
            non_zero_rows["sample_weight"] = 1.0
            feature_df = pd.concat([zero_rows, non_zero_rows]).sort_values(
                by=self.ts_id_cols + [self.period_col]
            )
            self.logger.info(
                "Downsampled all-zero training rows (frac=%.2f, weight=%.2f): %d -> %d rows in %.2fs",
                self.downsample_zeros_frac,
                1.0 / float(self.downsample_zeros_frac),
                rows_before,
                len(feature_df),
                time.perf_counter() - t0,
            )
        self.df = feature_df

    def _create_tmp_col_for_train(self, col_name: str, post_first_sale: bool = True) -> str:
        """
        Creates a temporary column `tmp_<col_name>` on `self.df` whose values are masked
        to `NaN` on all test rows (`period >= test_start_period`) and, when
        `post_first_sale=True` (default), also masked to `NaN` on pre-launch zeros prior
        to each series' first positive training observation (unless a series is all-zero
        across the entire training window, in which case all training zeros are retained).

        Why it is needed
        ----------------
        Allows Pandas `.groupby().transform(...)` and distribution fitting (`_fit_distributions`)
        to operate on the full panel while strictly ignoring test-period observations and
        pre-launch structural zeros.
        """
        tmp_col = f"tmp_{col_name}"
        is_train = (
            (self.df[self.period_col] < self.test_start_period).to_numpy()
            if self.test_start_period is not None
            else np.ones(len(self.df), dtype=bool)
        )
        raw_vals = self.df[self.var_col].to_numpy(dtype=np.float64, copy=False)
        if post_first_sale:
            pos_train = (is_train & (raw_vals > 0.0)).astype(np.int64)
            group_keys = [self.df[c] for c in self.ts_id_cols]
            cum_pos = (
                pd.Series(pos_train, index=self.df.index)
                .groupby(group_keys, observed=True)
                .cumsum()
                .to_numpy()
            )
            has_any_pos = (
                pd.Series(pos_train, index=self.df.index)
                .groupby(group_keys, observed=True)
                .transform("max")
                .to_numpy()
                > 0
            )
            keep_mask = is_train & ((cum_pos > 0) | (~has_any_pos))
            self.df[tmp_col] = np.where(keep_mask, raw_vals, np.nan)
        else:
            self.df[tmp_col] = np.where(is_train, raw_vals, np.nan)
        return tmp_col

    def _add_overdispersion_flag(self, grouped: DataFrameGroupBy | None = None):
        """
        Computes per-series post-first-sale training dispersion and Syntetos-Boylan-Croston
        (SBC) demand classification indicators via :func:`classify_demand_regimes`.
        When OOS de-censoring is active, evaluates regimes on the de-censored training series
        so stockout zeros do not misclassify smooth sellers as intermittent.
        """
        train_slice = (
            self.df[self.df[self.period_col] < self.test_start_period]
            if self.test_start_period is not None
            else self.df
        )
        dec_col = f"{self.var_col}_decensored"
        regime_var_col = dec_col if (self.oos_decensoring_active_ and dec_col in train_slice.columns) else self.var_col
        sbc_df = classify_demand_regimes(
            train_slice,
            ts_id_cols=self.ts_id_cols,
            period_col=self.period_col,
            var_col=regime_var_col,
            freq=self.freq,
        )
        attach_cols = [
            "adi",
            "cv2",
            "zero_rate",
            "overdispersion",
            "positive_overdispersion",
            "velocity_tier",
            "demand_regime",
            "demand_regime_name",
        ]
        drop_existing = [c for c in attach_cols if c in self.df.columns]
        if drop_existing:
            self.df = self.df.drop(columns=drop_existing)
        self.df = pd.merge(
            self.df,
            sbc_df[self.ts_id_cols + attach_cols],
            on=self.ts_id_cols,
            how="left",
        )
        for int_col in ("overdispersion", "positive_overdispersion", "velocity_tier"):
            self.df[int_col] = self.df[int_col].fillna(0).astype(int)
        self.df["demand_regime"] = self.df["demand_regime"].fillna(2).astype(int)
        self.df["demand_regime_name"] = (
            self.df["demand_regime_name"].astype(str).replace({"nan": "intermittent", "None": "intermittent"}).astype("category")
        )

    def _fit_distributions(
        self,
        grouped: DataFrameGroupBy | None = None,
        use_best_fit_feature: bool = False,
        one_hot: bool = True,
    ):
        """
        Fits the best-fitting discrete parametric family (`nbinom`, `binom`, `poisson`,
        `geom`, `uniform`, `hurdle_poisson`, `hurdle_nbinom`) to each series' post-first-sale
        training observations via the parallel Numba kernel
        :func:`opti_stock.distributions.probability_utils.fit_best_parametric_batch` (using
        right-censored Expected-Histogram EM when ``oos_decensoring_active_`` is enabled).

        Why it is needed
        ----------------
        1. Populates `best_fit`, `distr_param_0`, `distr_param_1`, and `distr_param_2` on
           each row. During `DDLTCalculator` execution, if a lead-time support point `l`
           exceeds the number of explicitly forecasted horizons `H`, DDLT uses this series'
           historical `best_fit` distribution as the stationary fallback distribution for
           horizons `>= H`.
        2. Powers optional right-censored Out-Of-Stock (OOS) demand de-censoring via
           ``E[D | D >= c]`` when stockout / inventory columns are provided.
        3. Optionally exposes `best_fit` as a one-hot or categorical model feature when
           `use_best_fit_feature=True`.
        """
        t0 = time.perf_counter()
        self.logger.info("Fitting historical parametric distributions across %d series...", self.num_ts)

        n_rows = len(self.df)
        is_train = (
            (self.df[self.period_col] < self.test_start_period).to_numpy()
            if self.test_start_period is not None
            else np.ones(n_rows, dtype=bool)
        )
        src_col = f"{self.var_col}_raw" if f"{self.var_col}_raw" in self.df.columns else self.var_col
        raw_vals = self.df[src_col].to_numpy(dtype=np.float64, copy=False)
        has_cens = self.oos_decensoring_active_ and ("is_censored" in self.df.columns)
        cens_arr = (
            self.df["is_censored"].to_numpy(dtype=np.uint8, copy=False)
            if has_cens
            else np.zeros(n_rows, dtype=np.uint8)
        )

        # Series integer group index [0 .. m - 1] preserving self.df appearance order:
        series_idx = (
            self.df.groupby(self.ts_id_cols, observed=True, sort=False)
            .ngroup()
            .to_numpy(dtype=np.int64)
        )
        m_series = int(series_idx.max()) + 1 if n_rows > 0 else 0

        if m_series == 0:
            self.df["best_fit"] = pd.Series([], dtype="category")
            self.df["distr_param_0"] = np.empty(0, dtype=np.float64)
            self.df["distr_param_1"] = np.empty(0, dtype=np.float64)
            self.df["distr_param_2"] = np.empty(0, dtype=np.float64)
        else:
            # Post-first-sale active training mask (O(N) vectorized without DataFrame group copies):
            active_train = is_train & ((raw_vals > 0.0) | (cens_arr != 0))
            group_keys = [self.df[c] for c in self.ts_id_cols]
            cum_pos = (
                pd.Series(active_train.astype(np.int64), index=self.df.index)
                .groupby(group_keys, observed=True)
                .cumsum()
                .to_numpy()
            )
            series_has_pos = np.bincount(series_idx, weights=active_train.astype(np.int64), minlength=m_series) > 0
            keep_mask = is_train & ((cum_pos > 0) | (~series_has_pos[series_idx]))

            valid_pos = np.flatnonzero(keep_mask)
            valid_sidx = series_idx[valid_pos]
            if len(valid_sidx) > 1 and np.any(valid_sidx[1:] < valid_sidx[:-1]):
                order = np.argsort(valid_sidx, kind="mergesort")
                valid_pos = valid_pos[order]
                valid_sidx = valid_sidx[order]

            counts = np.bincount(valid_sidx, minlength=m_series)
            offsets = np.empty(m_series + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(counts, out=offsets[1:])

            flat_data = np.rint(np.nan_to_num(raw_vals[valid_pos], nan=0.0)).astype(np.int64)
            flat_cens = cens_arr[valid_pos] if has_cens else None

            names, param_cols = prob.fit_best_parametric_batch(
                flat_data,
                offsets,
                flat_censored=flat_cens,
                em_iters=self.decensor_em_iters,
            )

            # Broadcast back onto self.df in O(N) via integer Categorical codes (zero 5.9M-row pd.merge):
            unique_cats, inv_codes = np.unique(np.asarray(names, dtype=object), return_inverse=True)
            self.df["best_fit"] = pd.Categorical.from_codes(
                inv_codes[series_idx], categories=pd.Index(unique_cats)
            )
            self.df["distr_param_0"] = param_cols[series_idx, 0]
            self.df["distr_param_1"] = param_cols[series_idx, 1]
            self.df["distr_param_2"] = param_cols[series_idx, 2]

        self.logger.info("Historical distribution fitting completed in %.3fs", time.perf_counter() - t0)

        if use_best_fit_feature:
            if one_hot:
                dummies = pd.get_dummies(
                    self.df["best_fit"], prefix="best_fit", dtype=int, drop_first=True
                )
                self.df = pd.concat([self.df, dummies], axis=1)
                self.feature_cols.extend([col for col in self.df.columns if col.startswith("best_fit_")])
            else:
                self.categorical_feature_cols.append("best_fit")

    def add_calendar_features(
        self,
        df_calendar: pd.DataFrame,
        day_of_week_col: str | None = None,
        use_week_end_feature: bool = False,
        use_day_of_week_features: bool = True,
        weekend_values: set[Any] | None = None,
        future_horizons: tuple[int, ...] | None = None,
    ):
        """
        Adds calendar features (day of week or weekend indicator) to the panel.

        Parameters
        ----------
        df_calendar : pd.DataFrame
            Calendar table containing `self.period_col` and `day_of_week_col`.
            In production, `df_calendar` may extend into future periods beyond
            `self.end_period` so `future_horizons` leads can be attached.
        weekend_values : set, optional
            Values in `day_of_week_col` that represent weekend days. Defaults to
            `{1, 2}` when `day_of_week_col` is provided (M5 convention where `wday=1` is
            Saturday and `wday=2` is Sunday) or `{5, 6}` when inferred from a datetime
            `period_col` (Pandas Monday=0 .. Sunday=6 convention).
        future_horizons : tuple[int, ...], optional
            Future offsets `(1, 2, ...)` for which future calendar features from
            `df_calendar` are attached to origin period `t` via negative lags `(-1, -2, ...)`
            on `add_feature` (works even when `t + h > self.end_period`).
        """
        if use_week_end_feature and use_day_of_week_features:
            raise ValueError("Only one of 'use_week_end_feature' or 'use_day_of_week_features' can be True")

        self.logger.info("Adding calendar features (col=%s, weekend=%s, day_of_week=%s)...", day_of_week_col, use_week_end_feature, use_day_of_week_features)
        if day_of_week_col is not None and future_horizons:
            lead_lags = tuple(-h for h in future_horizons if h > 0)
            self.add_feature(
                df_calendar,
                day_of_week_col,
                join_on=[],
                is_cat_feature=use_day_of_week_features,
                lags=lead_lags,
            )
            return

        self.feature_spec.calendar_specs.append(
            CalendarFeatureSpec(
                day_of_week_col=day_of_week_col,
                use_week_end_feature=use_week_end_feature,
                use_day_of_week_features=use_day_of_week_features,
                weekend_values=sorted(weekend_values) if weekend_values is not None else None,
                future_horizons=list(future_horizons) if future_horizons is not None else None,
            )
        )

        df_cal = df_calendar.copy()
        df_cal[self.period_col] = df_cal[self.period_col].astype(self.df[self.period_col].dtype)
        if day_of_week_col is not None:
            df_cal[day_of_week_col] = df_cal[day_of_week_col].astype("category")
            self.df = pd.merge(
                self.df,
                df_cal[[self.period_col, day_of_week_col]].drop_duplicates(),
                on=self.period_col,
                how="left",
            )
        if use_week_end_feature:
            self._add_weekend_feature(day_of_week_col, weekend_values=weekend_values)
        if use_day_of_week_features:
            self._add_day_of_week_features(day_of_week_col, self.use_one_hot_encoding)
        self._sync_feature_spec()

    def _add_weekend_feature(self, day_of_week_col: str | None = None, weekend_values: set[Any] | None = None):
        """Creates binary `is_weekend` feature column and appends it to `self.feature_cols`."""
        if day_of_week_col is None:
            wknd = weekend_values if weekend_values is not None else {5, 6}
            self.df["is_weekend"] = np.where(
                pd.to_datetime(self.df[self.period_col]).dt.day_of_week.isin(wknd), 1, 0
            )
        else:
            # Default {1, 2} preserves M5 Saturday/Sunday convention when not overridden:
            wknd = weekend_values if weekend_values is not None else {1, 2}
            self.df["is_weekend"] = np.where(self.df[day_of_week_col].isin(wknd), 1, 0)
        self.feature_cols.append("is_weekend")

    def _add_day_of_week_features(self, day_of_week_col: str | None, one_hot: bool = True):
        """Encodes `day_of_week_col` either as `drop_first=True` one-hot dummies or as a categorical feature."""
        if day_of_week_col is None:
            day_of_week_col = "wday"
            self.df["wday"] = pd.to_datetime(self.df[self.period_col]).dt.day_of_week
        if one_hot:
            self.df = pd.get_dummies(self.df, columns=[day_of_week_col], dtype=int, drop_first=True)
            self.feature_cols.extend(
                [col for col in self.df.columns if col.startswith(f"{day_of_week_col}_")]
            )
        else:
            self.df[day_of_week_col] = self.df[day_of_week_col].astype("category")
            self.categorical_feature_cols.append(day_of_week_col)

    def add_feature(
        self,
        df_feature: pd.DataFrame,
        feature_name: str,
        join_on: list[str],
        is_cat_feature: bool = False,
        default_value: Any = np.nan,
        lags: tuple[int, ...] | None = None,
        rolling_windows: tuple[int, ...] | None = None,
        relative_rolling_windows: tuple[int, ...] | None = None,
        align_to_target_horizon: bool = False,
    ):
        """
        Merges an external numerical or categorical covariate onto the panel, with optional
        lags (including negative lags `-h` for future-known covariates at `t + h`),
        rolling windows, relative rolling deviations (`<feature>_rel_<w> = <feature> - rolling_mean_<w>`),
        and automatic target-horizon alignment (`align_to_target_horizon=True`).

        Why negative lags are precomputed before merging
        ------------------------------------------------
        In production mode (`num_test_days = 0`), `self.df` only contains periods up to the
        latest observed sales date `self.end_period`. However, `df_feature` (such as a future
        calendar, SNAP schedule, or planned price table) often contains rows for future periods
        `self.end_period + 1, ..., self.end_period + H`. If we merged `df_feature` onto `self.df`
        first and then shifted by `-h`, those future rows would be lost during the left join!
        By shifting negative lags (`lag < 0`, named `<feature>_lag_minus_<h>`) on `df_feature`
        *before* merging onto `self.df`, the row at `self.end_period` receives the future
        covariate values from `self.end_period + h`.

        When `align_to_target_horizon=True`, future leads `-1, ..., -(num_future_targets - 1)`
        are automatically attached and registered in `self.target_horizon_map` so horizon `h`
        (`target_t_plus_h`) strictly receives the covariate value from period `t + h`.
        """
        t0 = time.perf_counter()
        self.logger.info(
            "Adding external feature '%s' (join_on=%s, cat=%s, lags=%s, rolling=%s, rel_rolling=%s, align_horizon=%s)...",
            feature_name,
            join_on,
            is_cat_feature,
            lags,
            rolling_windows,
            relative_rolling_windows,
            align_to_target_horizon,
        )
        self.feature_spec.external_specs.append(
            ExternalFeatureSpec(
                feature_name=feature_name,
                join_on=list(join_on),
                is_cat_feature=is_cat_feature,
                default_value=default_value,
                lags=list(lags) if lags is not None else None,
                rolling_windows=list(rolling_windows) if rolling_windows is not None else None,
                relative_rolling_windows=(
                    list(relative_rolling_windows) if relative_rolling_windows is not None else None
                ),
                align_to_target_horizon=bool(align_to_target_horizon),
            )
        )
        df_feat = df_feature.copy()
        keys = list(join_on) + [self.period_col]
        df_feat = df_feat[keys + [feature_name]].drop_duplicates()

        effective_lags: list[int] = list(lags) if lags is not None else []
        if align_to_target_horizon and self.num_future_targets > 1:
            existing_set = set(effective_lags)
            for h in range(1, self.num_future_targets):
                if -h not in existing_set:
                    effective_lags.append(-h)
                    existing_set.add(-h)

        # Pre-compute negative lags (future leads) on df_feat before merging so future rows beyond
        # self.end_period are preserved for production inference at self.end_period:
        precomputed_lead_cols: list[str] = []
        lead_col_to_horizon: dict[str, int] = {}
        remaining_lags: list[int] = []
        if effective_lags:
            df_feat = df_feat.sort_values(by=keys)
            feat_grouped = df_feat.groupby(join_on, observed=True)[feature_name] if join_on else None
            for lag in effective_lags:
                if lag < 0:
                    col_name = f"{feature_name}_lag_{lag}".replace("-", "minus_")
                    if feat_grouped is not None:
                        df_feat[col_name] = feat_grouped.shift(lag)
                    else:
                        df_feat[col_name] = df_feat[feature_name].shift(lag)
                    precomputed_lead_cols.append(col_name)
                    lead_col_to_horizon[col_name] = abs(int(lag))
                else:
                    remaining_lags.append(lag)

        if not join_on:
            # Period-only covariate (e.g., calendar features): fill on the small period table before merging
            for col_name in [feature_name, *precomputed_lead_cols]:
                df_feat[col_name] = df_feat[col_name].ffill().bfill().fillna(default_value)

        df_feat[self.period_col] = df_feat[self.period_col].astype(self.df[self.period_col].dtype)
        for col in join_on:
            df_feat[col] = df_feat[col].astype("category")

        self.df = pd.merge(
            self.df, df_feat[keys + [feature_name] + precomputed_lead_cols], on=keys, how="left"
        ).sort_values(by=self.ts_id_cols + [self.period_col])
        gdf = None
        for col_name in [feature_name, *precomputed_lead_cols]:
            if self.df[col_name].isna().any():
                if gdf is None:
                    gdf = self.df.groupby(self.ts_id_cols, observed=True)
                self.df[col_name] = gdf[col_name].ffill().bfill().fillna(default_value)

        # Positive lags on the merged panel:
        cols_lags = list(precomputed_lead_cols)
        for lag in remaining_lags:
            if gdf is None:
                gdf = self.df.groupby(self.ts_id_cols, observed=True)
            col_name = f"{feature_name}_lag_{lag}".replace("-", "minus_")
            self.df[col_name] = gdf[feature_name].shift(lag)
            cols_lags.append(col_name)

        # Rolling means and relative rolling deviations on the merged panel:
        cols_rolling = []
        cols_rel_rolling = []
        if not is_cat_feature and (rolling_windows is not None or relative_rolling_windows is not None):
            group_keys = [self.df[c] for c in self.ts_id_cols]
            all_windows = sorted(set((rolling_windows or ()) + (relative_rolling_windows or ())))
            rmean_cache: dict[int, pd.Series] = {}
            for window in all_windows:
                roll_obj = self.df[feature_name].groupby(group_keys, observed=True).rolling(
                    window=window, min_periods=1
                )
                rmean_cache[window] = roll_obj.mean().reset_index(
                    level=list(range(len(self.ts_id_cols))), drop=True
                )
            if rolling_windows is not None:
                for window in rolling_windows:
                    col_name = f"{feature_name}_rolling_mean_{window}"
                    self.df[col_name] = rmean_cache[window]
                    cols_rolling.append(col_name)
            if relative_rolling_windows is not None:
                for window in relative_rolling_windows:
                    rel_col = f"{feature_name}_rel_{window}"
                    self.df[rel_col] = (self.df[feature_name] - rmean_cache[window]).fillna(0.0)
                    cols_rel_rolling.append(rel_col)

        generated_cols = cols_lags + cols_rolling + cols_rel_rolling
        for col in generated_cols:
            if self.df[col].isna().any():
                if gdf is None:
                    gdf = self.df.groupby(self.ts_id_cols, observed=True)
                self.df[col] = gdf[col].ffill().bfill().fillna(default_value)

        feature_list = [feature_name] + generated_cols
        non_base_prefixes = tuple(f"{p}_" for p in generated_cols)
        if is_cat_feature and self.use_one_hot_encoding:
            original_cols = self.df.columns.copy()
            self.df = pd.get_dummies(self.df, columns=feature_list, dtype=int, drop_first=True)
            new_cols = list(self.df.columns.difference(original_cols))
            self.feature_cols.extend(new_cols)
            for lead_prefix, h_val in lead_col_to_horizon.items():
                for c in new_cols:
                    if c.startswith(f"{lead_prefix}_"):
                        self.future_lead_horizon_map[c] = h_val
                        if align_to_target_horizon:
                            self.target_horizon_map[c] = h_val
            if align_to_target_horizon:
                for c in new_cols:
                    if c.startswith(f"{feature_name}_") and not c.startswith(non_base_prefixes):
                        self.target_horizon_map[c] = 0
        elif is_cat_feature and not self.use_one_hot_encoding:
            for f in feature_list:
                self.df[f] = self.df[f].astype("category")
                self.categorical_feature_cols.append(f)
            self.future_lead_horizon_map.update(lead_col_to_horizon)
            if align_to_target_horizon:
                self.target_horizon_map[feature_name] = 0
                self.target_horizon_map.update(lead_col_to_horizon)
        else:
            self.feature_cols.extend(feature_list)
            self.future_lead_horizon_map.update(lead_col_to_horizon)
            if align_to_target_horizon:
                self.target_horizon_map[feature_name] = 0
                self.target_horizon_map.update(lead_col_to_horizon)
        self._sync_feature_spec()
        self.logger.info("Feature '%s' added in %.2fs", feature_name, time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Pluggable feature blocks (calendar dimension, annual lags, event lifts, ...)
    # ------------------------------------------------------------------
    def add_feature_block(self, block: Any, calendar_df: pd.DataFrame | None = None) -> list[str]:
        """
        Applies a :class:`~opti_stock.features.blocks.FeatureBlock` to this panel and records
        its configuration in ``feature_spec.block_specs`` so ``transform`` replays it at inference time.

        Parameters
        ----------
        block : FeatureBlock
            E.g. ``CalendarFeatureBlock``, ``AnnualLagBlock``, ``EventLiftBlock``, ``DemandStatsBlock``,
            ``HierarchyBlock``.
        calendar_df : pd.DataFrame, optional
            Needed only on first application when ``period_col`` holds integers: a table with
            ``period_col`` and a ``date`` column defining the period -> date mapping.

        Returns
        -------
        list[str]
            Names of the feature columns created.
        """
        t0 = time.perf_counter()
        created = block.apply(self, calendar_df=calendar_df)
        self.feature_spec.block_specs.append(block.to_config())
        self._sync_feature_spec()
        self.logger.info(
            "Feature block '%s' added %d columns in %.2fs", getattr(block, "kind", type(block).__name__), len(created), time.perf_counter() - t0
        )
        return created

    # ------------------------------------------------------------------
    # Delegation methods to GLMForecaster, CatBoostQuantileForecaster, and DDLTCalculator
    # ------------------------------------------------------------------
    def _period_positions(self, df: pd.DataFrame) -> pd.Series:
        """
        Returns the 0-based integer index into `self.periods` for every row's period in `df`.

        Where it is used
        ----------------
        Used by `CatBoostQuantileForecaster.fit` to compute exact period offsets (`target_pos =
        group_pos + h`) when partitioning training and validation windows without look-ahead leakage.
        """
        values = df[self.period_col]
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype(values.cat.categories.dtype)
        positions = np.searchsorted(np.asarray(self.periods), values.to_numpy())
        return pd.Series(positions, index=df.index)

    def _target_offset(self, target_col: str) -> int:
        """Extracts integer horizon offset `h` from column name `'target_t_plus_<h>'`."""
        return int(target_col.rsplit("_", 1)[-1])

    # ==================================================================
    # Legacy / Deprecated Model Delegation Wrappers
    # ------------------------------------------------------------------
    # NOTE: DiscreteTimeSeries is strictly a panel-building and feature-engineering
    # pipeline. Calling `ts.train_*`, `ts.predict_*`, or `ts.compute_lead_time_demand_*`
    # is deprecated; instantiate forecasters directly from `opti_stock.models`
    # (e.g., `GLMForecaster(...).fit(ts)`, `CatBoostQuantileForecaster(...).fit(ts)`,
    # `XGBoostQuantileForecaster(...).fit(ts)`).
    # ==================================================================

    def train_glm(
        self,
        train_groups: tuple[str, ...] | list[str] | None = None,
        hurdle: bool = False,
        velocity_tiers: bool | str = False,
    ) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``GLMForecaster(train_groups=..., hurdle=..., velocity_tiers=...).fit(ts)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.train_glm() is deprecated; use GLMForecaster(...).fit(ts) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.glm import GLMForecaster

        return GLMForecaster(train_groups=train_groups, hurdle=hurdle, velocity_tiers=velocity_tiers).fit(self)

    def predict_glm(self, model_data: pd.DataFrame) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``GLMForecaster().predict(ts, model=model_data)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.predict_glm() is deprecated; use GLMForecaster().predict(ts, model=model_data) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.glm import GLMForecaster

        return GLMForecaster().predict(self, model=model_data)

    def _compute_forecasting_metrics(self, pred_df: pd.DataFrame, pred_columns: list[str]):
        """Legacy helper delegating to :func:`opti_stock.models.metrics.compute_forecasting_metrics`."""
        from opti_stock.models.metrics import compute_forecasting_metrics

        compute_forecasting_metrics(pred_df, self.target_cols, pred_columns)

    def compute_lead_time_demand_glm(
        self,
        gdf: pd.DataFrame,
        lead_time: DiscreteDistribution,
        cycle_time: int,
        glm_mu_cols: list[str] | None = None,
        glm_alpha_cols: list[str] | None = None,
        return_distribution: bool = False,
        pred_first_period: bool = True,
        glm_pi_cols: list[str] | None = None,
        glm_lambda_cols: list[str] | None = None,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``GLMForecaster.compute_ddlt(...)`` or ``DDLTCalculator.from_glm_group(...)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.compute_lead_time_demand_glm() is deprecated; "
            "use GLMForecaster.compute_ddlt(...) or DDLTCalculator.from_glm_group(...) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        return DDLTCalculator(lead_time, cycle_time).from_glm_group(
            gdf,
            lead_time,
            self.target_cols,
            glm_mu_cols=glm_mu_cols,
            glm_alpha_cols=glm_alpha_cols,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            period_col=self.period_col,
            glm_pi_cols=glm_pi_cols,
            glm_lambda_cols=glm_lambda_cols,
        )

    def train_catboost(
        self,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        train_groups: tuple[str, ...] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        catboost_params: dict[str, Any] | None = None,
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ) -> "CatBoostQuantileModel":
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``CatBoostQuantileForecaster(...).fit(ts)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.train_catboost() is deprecated; use CatBoostQuantileForecaster(...).fit(ts) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.catboost_forecaster import CatBoostQuantileForecaster

        forecaster = CatBoostQuantileForecaster(
            quantiles=quantiles,
            train_groups=train_groups,
            extra_cat_cols=extra_cat_cols,
            num_valid_periods=num_valid_periods if num_valid_days is None else num_valid_days,
            max_train_periods=max_train_periods if max_train_days is None else max_train_days,
            catboost_params=catboost_params,
        )
        return forecaster.fit(self)

    def predict_catboost(self, model: "CatBoostQuantileModel", tol: float = 1e-4) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``CatBoostQuantileForecaster(...).predict(ts, model=model)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.predict_catboost() is deprecated; "
            "use CatBoostQuantileForecaster(...).predict(ts, model=model) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.catboost_forecaster import CatBoostQuantileForecaster

        return CatBoostQuantileForecaster(quantiles=model.quantiles, tol=tol).predict(self, model=model)

    def train_xgboost(
        self,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        train_groups: tuple[str, ...] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        xgboost_params: dict[str, Any] | None = None,
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ) -> "XGBoostQuantileModel":
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``XGBoostQuantileForecaster(...).fit(ts)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.train_xgboost() is deprecated; use XGBoostQuantileForecaster(...).fit(ts) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.xgboost_quantile import XGBoostQuantileForecaster

        forecaster = XGBoostQuantileForecaster(
            quantiles=quantiles,
            train_groups=train_groups,
            extra_cat_cols=extra_cat_cols,
            num_valid_periods=num_valid_periods if num_valid_days is None else num_valid_days,
            max_train_periods=max_train_periods if max_train_days is None else max_train_days,
            xgboost_params=xgboost_params,
        )
        return forecaster.fit(self)

    def predict_xgboost(self, model: "XGBoostQuantileModel", tol: float = 1e-4) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``XGBoostQuantileForecaster(...).predict(ts, model=model)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.predict_xgboost() is deprecated; "
            "use XGBoostQuantileForecaster(...).predict(ts, model=model) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.xgboost_quantile import XGBoostQuantileForecaster

        return XGBoostQuantileForecaster(quantiles=model.quantiles, tol=tol).predict(self, model=model)

    def evaluate_quantile_forecasts(
        self,
        pred_df: pd.DataFrame,
        quantiles: tuple[float, ...],
        group_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use :func:`opti_stock.evaluate_quantile_forecasts` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.evaluate_quantile_forecasts() is deprecated; "
            "use opti_stock.evaluate_quantile_forecasts(...) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from opti_stock.models.metrics import evaluate_quantile_forecasts

        return evaluate_quantile_forecasts(pred_df, self.target_cols, quantiles, group_cols)

    def compute_lead_time_demand_catboost(
        self,
        gdf: pd.DataFrame,
        lead_time: DiscreteDistribution,
        cycle_time: int,
        quantiles: tuple[float, ...],
        return_distribution: bool = False,
        pred_first_period: bool = True,
        tol: float = 1e-4,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        .. deprecated:: 0.3
            Legacy wrapper. Use ``CatBoostQuantileForecaster.compute_ddlt(...)`` or
            ``DDLTCalculator.from_quantiles_group(...)`` directly.
        """
        warnings.warn(
            "DiscreteTimeSeries.compute_lead_time_demand_catboost() is deprecated; "
            "use CatBoostQuantileForecaster.compute_ddlt(...) or DDLTCalculator.from_quantiles_group(...) directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        return DDLTCalculator(lead_time, cycle_time, tol=tol).from_quantiles_group(
            gdf,
            lead_time,
            self.target_cols,
            quantiles=quantiles,
            return_distribution=return_distribution,
            pred_first_period=eff_first,
            period_col=self.period_col,
        )
