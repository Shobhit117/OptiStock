"""
Global Multi-Horizon CatBoost quantile forecaster (`models/catboost_forecaster.py`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd

from probabilistic_modeling.ddlt import DDLTCalculator
from probabilistic_modeling.distributions.discrete import DiscreteDistribution
from probabilistic_modeling.distributions.quantile import (
    DEFAULT_QUANTILES,
    quantiles_to_mean,
    validate_quantile_levels,
)
from probabilistic_modeling.models.base import (
    ProbabilisticForecaster,
    _apply_ddlt_across_groups,
    register_forecaster,
)
from probabilistic_modeling.models.contracts import ForecastRepresentation, ForecastSchema
from probabilistic_modeling.models.metrics import compute_forecasting_metrics

if TYPE_CHECKING:
    from probabilistic_modeling.models.catboost_quantile import CatBoostQuantileModel
    from probabilistic_modeling.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)


@register_forecaster("catboost")
class CatBoostQuantileForecaster(ProbabilisticForecaster):
    """
    Single Global Multi-Horizon CatBoost ``MultiQuantile`` forecaster with target-day
    covariate collapsing, Numba-accelerated quantile-to-distribution reconstruction,
    and DDLT calculation.

    What it does
    ------------
    - **Training (`fit`)**: Stacks all ``H`` forecast horizons (``target_t_plus_0 .. target_t_plus_{H-1}``)
      into a single unified panel per partition group, collapsing horizon-aligned future covariates
      (``<feat>`` + ``<feat>_lag_minus_<h>``) into unified target-day features ``<feat>(t + h)``,
      shifting relative rolling deviations ``<feat>_rel_<w>`` and integer ``wday`` to ``t + h``,
      adding explicit ``horizon`` and ``horizon_mod_7`` features, and fitting **one** joint
      ``CatBoostRegressor(loss_function='MultiQuantile:alpha=...')`` across all horizons and quantiles
      with a strictly leak-free temporal validation split (`num_valid_periods` prior to `test_start_period`).
    - **Prediction (`predict`)**: Scores all ``H`` horizons and ``K`` quantiles in a single batched
      ``CatBoostRegressor.predict`` call per group, applies non-crossing rearrangement and
      non-negativity clipping (`predict_catboost_quantile`), computes the implied discrete
      expected value `<target>_mu` via `quantiles_to_mean`, and attaches a typed :class:`ForecastSchema`.
    - **DDLT (`compute_ddlt`)**: Passes predicted quantile columns to
      `DDLTCalculator.from_quantiles_group`, which converts each row's quantiles into a
      `DiscreteDistribution` via `_quantiles_to_pmf_numba` and convolves them over the
      lead-time distribution.

    Note: The original 14-model per-horizon CatBoost implementation is available in
    :class:`probabilistic_modeling.models.legacy.LegacyPerHorizonCatBoostForecaster`.
    """

    forecaster_type = "catboost"

    def __init__(
        self,
        quantiles: tuple[float, ...] | list[float] = DEFAULT_QUANTILES,
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        catboost_params: dict[str, Any] | None = None,
        tol: float = 1e-4,
        restrict_future_leads: bool = False,
        velocity_tiers: bool | str = False,
        horizon_subsample_frac: float = 1.0,
        stacked_zero_subsample_frac: float = 0.25,
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ):
        super().__init__()
        if not (0.0 < float(horizon_subsample_frac) <= 1.0):
            raise ValueError(
                f"horizon_subsample_frac must be in (0.0, 1.0], got {horizon_subsample_frac}."
            )
        if not (0.0 < float(stacked_zero_subsample_frac) <= 1.0):
            raise ValueError(
                f"stacked_zero_subsample_frac must be in (0.0, 1.0], got {stacked_zero_subsample_frac}."
            )
        eff_valid = int(num_valid_days) if num_valid_days is not None else int(num_valid_periods)
        eff_max_train = max_train_days if max_train_days is not None else max_train_periods
        self.quantiles = tuple(float(q) for q in validate_quantile_levels(quantiles))
        self.train_groups = list(train_groups) if train_groups else []
        self.extra_cat_cols = tuple(extra_cat_cols)
        self.num_valid_periods = eff_valid
        self.num_valid_days = eff_valid
        self.max_train_periods = eff_max_train
        self.max_train_days = eff_max_train
        self.catboost_params = catboost_params
        self.tol = tol
        self.restrict_future_leads = restrict_future_leads
        self.velocity_tiers = velocity_tiers
        self.horizon_subsample_frac = float(horizon_subsample_frac)
        self.stacked_zero_subsample_frac = float(stacked_zero_subsample_frac)
        self.model: "CatBoostQuantileModel | None" = None

    def forecast_schema(self, target_cols: Sequence[str] | None = None) -> ForecastSchema:
        targets = (
            tuple(target_cols)
            if target_cols is not None
            else tuple(self.model.target_cols if self.model is not None else self.target_cols_)
        )
        q_levels = self.model.quantiles if self.model is not None else self.quantiles
        return ForecastSchema(
            target_cols=targets,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=q_levels,
            forecaster_type=self.forecaster_type,
        )

    def _resolve_velocity_col(self) -> str | None:
        if not self.velocity_tiers:
            return None
        if isinstance(self.velocity_tiers, str):
            val = self.velocity_tiers.strip().lower()
            if val in ("demand_regime", "sbc", "syntetos_boylan"):
                return "demand_regime"
            if val in ("demand_regime_name",):
                return "demand_regime_name"
            if val in ("velocity_tier", "velocity", "true"):
                return "velocity_tier"
            if val in ("false", "none", ""):
                return None
            raise ValueError(
                f"Unsupported velocity_tiers='{self.velocity_tiers}'. "
                "Use False, True, 'velocity_tier', 'demand_regime', or 'demand_regime_name'."
            )
        return "velocity_tier"

    def fit(self, ts: "DiscreteTimeSeries") -> "CatBoostQuantileModel":
        """
        Trains a single global multi-horizon ``CatBoostRegressor`` per partition group across
        all stacked horizons ``target_t_plus_0 .. target_t_plus_{H-1}`` and returns the fitted
        ``CatBoostQuantileModel`` container.
        """
        from probabilistic_modeling.models.catboost_quantile import (
            CatBoostQuantileModel,
            GLOBAL_MODEL_KEY,
            HorizonStackSpec,
            build_stacked_horizon_frame,
            stacked_fit_valid_indices,
            train_catboost_quantile_stacked,
        )

        t0 = time.perf_counter()
        self._bind_training_context(ts)
        partition_cols = list(self.train_groups)
        vel_col = self._resolve_velocity_col()
        if vel_col is not None and vel_col not in partition_cols and vel_col in ts.df.columns:
            partition_cols.append(vel_col)
        redundant_cats = {"demand_regime_name"} if "demand_regime" in partition_cols else set()
        available_extra_cats = [
            c
            for c in self.extra_cat_cols
            if c in ts.df.columns and c not in partition_cols and c not in redundant_cats
        ]
        cat_cols = list(dict.fromkeys(list(ts.categorical_feature_cols) + available_extra_cats))
        feature_cols = [c for c in ts.feature_cols if c not in cat_cols]
        self.feature_cols_ = list(feature_cols)
        self.cat_feature_cols_ = list(cat_cols)

        stack_spec = HorizonStackSpec.from_time_series(
            ts,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            restrict_future_leads=self.restrict_future_leads,
        )
        s_num_cols = stack_spec.stacked_num_cols
        s_cat_cols = stack_spec.stacked_cat_cols

        result = CatBoostQuantileModel(
            self.quantiles,
            list(ts.target_cols),
            feature_cols,
            cat_cols,
            partition_cols,
            stack_spec=stack_spec,
        )

        test_start_pos = (
            len(ts.periods) if ts.test_start_period is None else ts.periods.index(ts.test_start_period)
        )
        period_pos = ts._period_positions(ts.df)
        mask = ts.df["is_test"] == 0
        if self.max_train_periods is not None:
            mask &= period_pos >= test_start_pos - self.num_valid_periods - self.max_train_periods
        train_df = ts.df[mask]
        train_pos = period_pos[mask]

        groups = list(train_df.groupby(partition_cols, observed=True)) if partition_cols else [((), train_df)]
        task_type_label = str((self.catboost_params or {}).get("task_type", "CPU")).upper()
        logger.info(
            "Starting Global Multi-Horizon CatBoost training (task_type=%s, %d quantiles, %d group(s), %d stacked horizon(s), %d stacked num features, %d stacked cat features, zero_subsample=%.2f)...",
            task_type_label,
            len(self.quantiles),
            len(groups),
            len(ts.target_cols),
            len(s_num_cols),
            len(s_cat_cols),
            self.stacked_zero_subsample_frac,
        )

        base_seed = int((self.catboost_params or {}).get("random_seed", 42))
        for group_values, group_df in groups:
            g_t0 = time.perf_counter()
            key = CatBoostQuantileModel.group_key(group_values) if partition_cols else ()
            group_pos_arr = train_pos.loc[group_df.index].to_numpy(dtype=np.int64, copy=False)
            fit_idx_per_h, fit_wscale_per_h, val_idx_per_h = stacked_fit_valid_indices(
                group_df,
                group_pos_arr,
                stack_spec,
                test_start_pos,
                self.num_valid_periods,
                stacked_zero_subsample_frac=self.stacked_zero_subsample_frac,
                horizon_subsample_frac=self.horizon_subsample_frac,
                base_seed=base_seed,
            )

            X_train, y_train, w_train = build_stacked_horizon_frame(
                group_df,
                stack_spec,
                fit_idx_per_h,
                include_targets=True,
                weight_col="sample_weight",
                weight_scales_per_horizon=fit_wscale_per_h,
            )
            X_val, y_val, w_val = (
                build_stacked_horizon_frame(
                    group_df,
                    stack_spec,
                    val_idx_per_h,
                    include_targets=True,
                    weight_col="sample_weight",
                )
                if self.num_valid_periods > 0
                else (None, None, None)
            )
            logger.info(
                "Training Global CatBoost model for group %s across %d horizons: %d stacked train rows, %d stacked validation rows...",
                key or "(all)",
                len(stack_spec.target_cols),
                len(X_train),
                0 if X_val is None else len(X_val),
            )
            cb_model = train_catboost_quantile_stacked(
                X_train=X_train,
                y_train=y_train,
                feature_cols=s_num_cols,
                cat_feature_cols=s_cat_cols,
                quantiles=self.quantiles,
                w_train=w_train,
                X_eval=X_val,
                y_eval=y_val,
                w_eval=w_val,
                params=self.catboost_params,
            )
            result.models[key] = {GLOBAL_MODEL_KEY: cb_model}
            logger.info(
                "Completed Global CatBoost model for group %s in %.2fs (best iteration: %s)",
                key or "(all)",
                time.perf_counter() - g_t0,
                cb_model.get_best_iteration(),
            )

        self.model = result
        logger.info("Finished Global Multi-Horizon CatBoost training in %.2fs", time.perf_counter() - t0)
        return result

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: "CatBoostQuantileModel | None" = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """
        Generates quantile forecast columns (`<target>_q<level>`) and implied discrete
        mean columns (`<target>_mu`) across all horizons in a single batched pass per group,
        plus cumulative error metrics.
        """
        from probabilistic_modeling.models.catboost_quantile import (
            GLOBAL_MODEL_KEY,
            build_stacked_horizon_frame,
            predict_catboost_quantile,
        )

        t0 = time.perf_counter()
        cb_container = model if model is not None else self.model
        if cb_container is None:
            raise ValueError("CatBoostQuantileForecaster has not been fitted yet.")

        test_data, target_cols, _, _ = self._resolve_inference_inputs(
            ts=ts,
            df=df,
            period=period,
            fallback_target_cols=cb_container.target_cols,
            fallback_feature_cols=cb_container.feature_cols,
        )
        levels = np.asarray(cb_container.quantiles, dtype=np.float64)
        for tier_col in ("velocity_tier", "demand_regime"):
            if tier_col in cb_container.train_groups and tier_col not in test_data.columns:
                test_data[tier_col] = 2 if tier_col == "demand_regime" else 0
        if (
            "demand_regime_name" in cb_container.train_groups or "demand_regime_name" in cb_container.cat_feature_cols
        ) and "demand_regime_name" not in test_data.columns:
            from probabilistic_modeling.time_series import DEMAND_REGIME_NAMES

            if "demand_regime" in test_data.columns:
                test_data["demand_regime_name"] = (
                    test_data["demand_regime"].map(DEMAND_REGIME_NAMES).fillna("intermittent").astype("category")
                )
            else:
                test_data["demand_regime_name"] = pd.Series(
                    ["intermittent"] * len(test_data), index=test_data.index, dtype="category"
                )
        logger.info(
            "Generating CatBoost quantile predictions for %d rows across %d horizons (%d quantiles)...",
            len(test_data),
            len(cb_container.target_cols),
            len(levels),
        )
        preds = {target: np.full((len(test_data), len(levels)), np.nan) for target in cb_container.target_cols}

        if len(test_data) > 0:
            if cb_container.train_groups:
                groups = test_data.groupby(cb_container.train_groups, observed=True).indices
            else:
                groups = {(): np.arange(len(test_data))}

            for group_values, idx in groups.items():
                if len(idx) == 0:
                    continue
                key = cb_container.group_key(group_values) if cb_container.train_groups else ()
                group_models = cb_container.models.get(key)
                if group_models is None and cb_container.train_groups:
                    tier_indices = [
                        i
                        for i, c in enumerate(cb_container.train_groups)
                        if c in ("velocity_tier", "demand_regime", "demand_regime_name")
                    ]
                    if tier_indices:
                        t_idx = tier_indices[-1]
                        for cand in ("1", "0", "2", "3", "intermittent", "lumpy", "erratic", "smooth"):
                            cand_key = list(key)
                            cand_key[t_idx] = cand
                            group_models = cb_container.models.get(tuple(cand_key))
                            if group_models is not None:
                                break
                if group_models is None:
                    logger.warning("No CatBoost model available for group %s; skipping %d rows", key, len(idx))
                    continue

                group_df = test_data.iloc[idx]
                stack_spec = getattr(cb_container, "stack_spec", None)
                if stack_spec is not None and GLOBAL_MODEL_KEY in group_models:
                    cb_model = group_models[GLOBAL_MODEL_KEY]
                    m_rows = len(group_df)
                    full_idx = np.arange(m_rows, dtype=np.intp)
                    X_stacked, _, _ = build_stacked_horizon_frame(
                        group_df,
                        stack_spec,
                        [full_idx] * len(stack_spec.target_cols),
                        include_targets=False,
                    )
                    s_num_cols = stack_spec.stacked_num_cols
                    s_cat_cols = stack_spec.stacked_cat_cols
                    stacked_preds = predict_catboost_quantile(
                        cb_model, X_stacked, s_num_cols, s_cat_cols
                    )
                    for h_i, target in enumerate(stack_spec.target_cols):
                        preds[target][idx] = stacked_preds[h_i * m_rows : (h_i + 1) * m_rows]
                else:
                    for target, cb_model in group_models.items():
                        h_num_cols, h_cat_cols = cb_container.features_for_target(target)
                        preds[target][idx] = predict_catboost_quantile(
                            cb_model, group_df, h_num_cols, h_cat_cols
                        )

        schema = ForecastSchema(
            target_cols=cb_container.target_cols,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=cb_container.quantiles,
            forecaster_type=self.forecaster_type,
        )
        new_cols = {}
        for target, arr in preds.items():
            for j, col in enumerate(schema.quantile_cols(target)):
                new_cols[col] = arr[:, j]
            mu = np.full(len(arr), np.nan)
            valid = ~np.isnan(arr).any(axis=1)
            if np.any(valid):
                mu[valid] = quantiles_to_mean(levels, arr[valid], self.tol)
            new_cols[schema.mean_col(target)] = mu
        test_data = pd.concat([test_data, pd.DataFrame(new_cols, index=test_data.index)], axis=1)

        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(cb_container.target_cols))
        schema.attach(test_data)
        logger.info("CatBoost predictions and distribution means completed in %.2fs", time.perf_counter() - t0)
        return test_data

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
        model: "CatBoostQuantileModel | None" = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        Generates CatBoost quantile predictions and propagates them through
        `DDLTCalculator.from_quantiles_group` across all `lead_time_keys` groups.
        """
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        cb_container = model if model is not None else self.model
        if cb_container is None:
            raise ValueError("CatBoostQuantileForecaster has not been fitted yet.")

        schema = ForecastSchema(
            target_cols=cb_container.target_cols,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=cb_container.quantiles,
            forecaster_type=self.forecaster_type,
        )
        if df is not None and period is None and schema.has_predictions(df):
            predictions = df.copy()
        else:
            predictions = self.predict(ts, df=df, model=cb_container, period=period)
        _, target_cols, _, period_col = self._resolve_inference_inputs(
            ts=ts,
            df=predictions,
            fallback_target_cols=cb_container.target_cols,
        )
        return _apply_ddlt_across_groups(
            predictions=predictions,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            service_levels=service_levels,
            return_distribution=return_distribution,
            group_fn=lambda gdf, lt_distr: DDLTCalculator(
                lt_distr, cycle_time, tol=self.tol, max_service_level=max_service_level
            ).from_quantiles_group(
                gdf,
                lt_distr,
                target_cols,
                cb_container.quantiles,
                return_distribution=return_distribution,
                pred_first_period=eff_first,
                period_col=period_col,
            ),
        )

    def save(self, out_dir: Path | str, prefix: str = "catboost") -> Path:
        """Persists the fitted `CatBoostQuantileForecaster` bundle to `out_dir`."""
        if self.model is None:
            raise ValueError("CatBoostQuantileForecaster has not been fitted yet.")
        out_path = Path(out_dir)
        self._save_base_context(
            out_path,
            extra_meta={
                "quantiles": list(self.quantiles),
                "train_groups": self.train_groups,
                "extra_cat_cols": list(self.extra_cat_cols),
                "num_valid_periods": self.num_valid_periods,
                "num_valid_days": self.num_valid_periods,
                "max_train_periods": self.max_train_periods,
                "max_train_days": self.max_train_periods,
                "catboost_params": self.catboost_params,
                "tol": self.tol,
                "restrict_future_leads": self.restrict_future_leads,
                "velocity_tiers": self.velocity_tiers,
                "horizon_subsample_frac": self.horizon_subsample_frac,
                "stacked_zero_subsample_frac": self.stacked_zero_subsample_frac,
                "prefix": prefix,
            },
        )
        self.model.save(out_path, prefix=prefix)
        return out_path

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "catboost") -> "CatBoostQuantileForecaster":
        """Restores a fitted `CatBoostQuantileForecaster` from `out_dir`."""
        from probabilistic_modeling.models.catboost_quantile import CatBoostQuantileModel

        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        saved_prefix = meta.get("prefix", prefix)
        cb_model = CatBoostQuantileModel.load(out_path, prefix=saved_prefix)
        inferred_vel: bool | str = False
        if "demand_regime" in cb_model.train_groups:
            inferred_vel = "demand_regime"
        elif "demand_regime_name" in cb_model.train_groups:
            inferred_vel = "demand_regime_name"
        elif "velocity_tier" in cb_model.train_groups:
            inferred_vel = True
        forecaster = cls(
            quantiles=cb_model.quantiles,
            train_groups=meta.get(
                "train_groups",
                [
                    c
                    for c in cb_model.train_groups
                    if c not in ("velocity_tier", "demand_regime", "demand_regime_name")
                ],
            ),
            extra_cat_cols=tuple(meta.get("extra_cat_cols", ("item_id", "dept_id", "cat_id"))),
            num_valid_periods=int(meta.get("num_valid_periods", meta.get("num_valid_days", 28))),
            max_train_periods=meta.get("max_train_periods", meta.get("max_train_days")),
            catboost_params=meta.get("catboost_params"),
            tol=float(meta.get("tol", 1e-4)),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            velocity_tiers=meta.get("velocity_tiers", inferred_vel),
            horizon_subsample_frac=float(meta.get("horizon_subsample_frac", 1.0)),
            stacked_zero_subsample_frac=float(meta.get("stacked_zero_subsample_frac", 0.25)),
        )
        forecaster.model = cb_model
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(cb_model.target_cols)
            forecaster.feature_cols_ = list(cb_model.feature_cols)
            forecaster.cat_feature_cols_ = list(cb_model.cat_feature_cols)
        return forecaster
