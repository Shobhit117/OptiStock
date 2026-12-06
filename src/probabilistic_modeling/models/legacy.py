"""
Legacy probabilistic forecasting models (`models/legacy.py`).

What this module contains
-------------------------
Preserves the original per-horizon CatBoost implementation
(:class:`LegacyPerHorizonCatBoostForecaster` and :class:`LegacyPerHorizonCatBoostModel`),
which trains ``H`` independent ``CatBoostRegressor(loss_function='MultiQuantile:...')``
models per partition group (one separate GBDT ensemble per forecast horizon
``target_t_plus_0 .. target_t_plus_{H-1}``).

Why it was moved to ``legacy``
------------------------------
The primary :class:`~probabilistic_modeling.models.forecasters.CatBoostQuantileForecaster`
was upgraded to a **Single Global Multi-Horizon** architecture that stacks all ``H``
horizons into a unified panel with target-day-aligned covariates and an explicit
``horizon`` feature, reducing training time dramatically while sharing cross-horizon
statistical strength across all forecast horizons.

:class:`LegacyPerHorizonCatBoostForecaster` remains available for reproducibility,
ablation benchmarks, and loading legacy per-horizon ``catboost_meta.json`` model bundles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
from probabilistic_modeling.models.catboost_quantile import (
    predict_catboost_quantile,
    train_catboost_quantile,
)
from probabilistic_modeling.models.contracts import (
    ForecastRepresentation,
    ForecastSchema,
    quantile_col_name,
)
from probabilistic_modeling.models.metrics import compute_forecasting_metrics

if TYPE_CHECKING:
    from probabilistic_modeling.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)


@dataclass
class LegacyPerHorizonCatBoostModel:
    """
    Serializable container holding fitted per-group, per-horizon ``CatBoostRegressor``
    objects (14 separate models for a 14-day horizon) and their feature/quantile metadata.
    """

    quantiles: tuple[float, ...]
    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple, dict[str, Any]] = field(default_factory=dict)
    horizon_feature_cols: dict[str, list[str]] = field(default_factory=dict)
    horizon_cat_feature_cols: dict[str, list[str]] = field(default_factory=dict)

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        """Normalize a scalar or tuple of group values into a canonical tuple of strings."""
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def features_for_target(self, target_col: str) -> tuple[list[str], list[str]]:
        """Return ``(numerical_cols, categorical_cols)`` used by horizon ``target_col``."""
        num_cols = self.horizon_feature_cols.get(target_col, self.feature_cols)
        cat_cols = self.horizon_cat_feature_cols.get(target_col, self.cat_feature_cols)
        return num_cols, cat_cols

    def quantile_cols(self, target_col: str) -> list[str]:
        """Return the ordered list of quantile column names for ``target_col``."""
        return [quantile_col_name(target_col, q) for q in self.quantiles]

    def feature_importance(self) -> pd.DataFrame:
        """Return a tidy DataFrame of CatBoost feature importances across all groups and horizons."""
        rows = []
        for group_key, group_models in self.models.items():
            for target, model in group_models.items():
                for feat, imp in zip(model.feature_names_, model.get_feature_importance()):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, group_key)),
                            "target": target,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "catboost") -> None:
        """Save all per-horizon ``CatBoostRegressor`` models as ``.cbm`` files plus ``<prefix>_meta.json``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "architecture": "per_horizon",
            "quantiles": list(self.quantiles),
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "train_groups": self.train_groups,
            "horizon_feature_cols": self.horizon_feature_cols,
            "horizon_cat_feature_cols": self.horizon_cat_feature_cols,
            "models": [],
        }
        for group_key, group_models in self.models.items():
            group_str = "_".join(str(k) for k in group_key) or "all"
            for target, model in group_models.items():
                file_name = f"{prefix}_{group_str}_{target}.cbm"
                model.save_model(str(out_dir / file_name))
                meta["models"].append(
                    {
                        "group_key": [str(k) for k in group_key],
                        "target": target,
                        "file": file_name,
                        "best_iteration": model.get_best_iteration(),
                    }
                )
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "catboost") -> "LegacyPerHorizonCatBoostModel":
        """Reconstruct a :class:`LegacyPerHorizonCatBoostModel` from ``<prefix>_meta.json`` and ``.cbm`` files."""
        from catboost import CatBoostRegressor

        out_dir = Path(out_dir)
        with open(out_dir / f"{prefix}_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(
            tuple(meta["quantiles"]),
            meta["target_cols"],
            meta["feature_cols"],
            meta["cat_feature_cols"],
            meta["train_groups"],
            horizon_feature_cols=meta.get("horizon_feature_cols", {}),
            horizon_cat_feature_cols=meta.get("horizon_cat_feature_cols", {}),
        )
        for entry in meta["models"]:
            model = CatBoostRegressor()
            model.load_model(str(out_dir / entry["file"]))
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = model
        return obj


@register_forecaster("legacy_per_horizon_catboost")
class LegacyPerHorizonCatBoostForecaster(ProbabilisticForecaster):
    """
    Legacy per-horizon CatBoost ``MultiQuantile`` forecaster that fits ``H`` separate
    ``CatBoostRegressor`` models per partition group (one model per ``target_t_plus_h``).

    Retained for backward compatibility and benchmark comparisons against the primary
    single-model multi-horizon :class:`~probabilistic_modeling.models.forecasters.CatBoostQuantileForecaster`.
    """

    forecaster_type = "legacy_per_horizon_catboost"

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
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ):
        super().__init__()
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
        self.model: LegacyPerHorizonCatBoostModel | None = None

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

    def fit(self, ts: "DiscreteTimeSeries") -> LegacyPerHorizonCatBoostModel:
        """Train one separate ``CatBoostRegressor`` per ``(group, horizon)`` pair."""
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

        horizon_feature_cols = {}
        horizon_cat_feature_cols = {}
        for target in ts.target_cols:
            allowed_num = set(
                ts.get_features_for_horizon(target, restrict_future_leads=self.restrict_future_leads)
            )
            horizon_feature_cols[target] = [c for c in feature_cols if c in allowed_num]
            horizon_cat_feature_cols[target] = ts.get_cat_features_for_horizon(
                target,
                restrict_future_leads=self.restrict_future_leads,
                extra_cat_cols=available_extra_cats,
            )

        result = LegacyPerHorizonCatBoostModel(
            self.quantiles,
            list(ts.target_cols),
            feature_cols,
            cat_cols,
            partition_cols,
            horizon_feature_cols=horizon_feature_cols,
            horizon_cat_feature_cols=horizon_cat_feature_cols,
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

        groups = (
            list(train_df.groupby(partition_cols, observed=True))
            if partition_cols
            else [((), train_df)]
        )
        logger.info(
            "Starting Legacy Per-Horizon CatBoost training (%d quantiles, %d group(s), %d horizon(s))...",
            len(self.quantiles),
            len(groups),
            len(ts.target_cols),
        )

        n_horizons = len(ts.target_cols)
        for group_values, group_df in groups:
            key = LegacyPerHorizonCatBoostModel.group_key(group_values) if partition_cols else ()
            group_pos = train_pos.loc[group_df.index]
            for h_idx, target in enumerate(ts.target_cols, start=1):
                h_t0 = time.perf_counter()
                target_pos = group_pos + ts._target_offset(target)
                has_target = group_df[target].notna() & (target_pos < test_start_pos)
                valid_mask = has_target & (target_pos >= test_start_pos - self.num_valid_periods)
                fit_mask = has_target & ~valid_mask
                h_num_cols, h_cat_cols = result.features_for_target(target)
                logger.info(
                    "Training Legacy CatBoost model for group %s, horizon [%d/%d] (%s): %d train rows, %d validation rows...",
                    key or "(all)",
                    h_idx,
                    n_horizons,
                    target,
                    int(fit_mask.sum()),
                    int(valid_mask.sum()),
                )
                cb_model = train_catboost_quantile(
                    group_df[fit_mask],
                    h_num_cols,
                    h_cat_cols,
                    target,
                    self.quantiles,
                    eval_df=group_df[valid_mask] if self.num_valid_periods > 0 else None,
                    params=self.catboost_params,
                )
                result.models.setdefault(key, {})[target] = cb_model
                logger.info(
                    "Completed Legacy CatBoost model for group %s, %s in %.2fs (best iteration: %s)",
                    key or "(all)",
                    target,
                    time.perf_counter() - h_t0,
                    cb_model.get_best_iteration(),
                )
        self.model = result
        logger.info("Finished all Legacy Per-Horizon CatBoost models in %.2fs", time.perf_counter() - t0)
        return result

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: LegacyPerHorizonCatBoostModel | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """Generate quantile forecast columns and implied discrete mean columns across all horizons."""
        t0 = time.perf_counter()
        cb_container = model if model is not None else self.model
        if cb_container is None:
            raise ValueError("LegacyPerHorizonCatBoostForecaster has not been fitted yet.")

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
            "demand_regime_name" in cb_container.train_groups
            or "demand_regime_name" in cb_container.cat_feature_cols
        ) and "demand_regime_name" not in test_data.columns:
            from probabilistic_modeling.time_series import DEMAND_REGIME_NAMES

            if "demand_regime" in test_data.columns:
                test_data["demand_regime_name"] = (
                    test_data["demand_regime"]
                    .map(DEMAND_REGIME_NAMES)
                    .fillna("intermittent")
                    .astype("category")
                )
            else:
                test_data["demand_regime_name"] = pd.Series(
                    ["intermittent"] * len(test_data), index=test_data.index, dtype="category"
                )

        preds = {
            target: np.full((len(test_data), len(levels)), np.nan)
            for target in cb_container.target_cols
        }
        if cb_container.train_groups:
            groups = test_data.groupby(cb_container.train_groups, observed=True).indices
        else:
            groups = {(): np.arange(len(test_data))}

        for group_values, idx in groups.items():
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
                logger.warning(
                    "No Legacy CatBoost model available for group %s; skipping %d rows",
                    key,
                    len(idx),
                )
                continue
            group_df = test_data.iloc[idx]
            for target, cb_model in group_models.items():
                h_num_cols, h_cat_cols = cb_container.features_for_target(target)
                preds[target][idx] = predict_catboost_quantile(
                    cb_model, group_df, h_num_cols, h_cat_cols
                )

        new_cols = {}
        for target, arr in preds.items():
            for j, col in enumerate(cb_container.quantile_cols(target)):
                new_cols[col] = arr[:, j]
            mu = np.full(len(arr), np.nan)
            valid = ~np.isnan(arr).any(axis=1)
            if np.any(valid):
                mu[valid] = quantiles_to_mean(levels, arr[valid], self.tol)
            new_cols[f"{target}_mu"] = mu
        test_data = pd.concat([test_data, pd.DataFrame(new_cols, index=test_data.index)], axis=1)

        schema = ForecastSchema(
            target_cols=cb_container.target_cols,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=cb_container.quantiles,
            forecaster_type=self.forecaster_type,
        )
        compute_forecasting_metrics(
            test_data, target_cols, schema.mean_cols(cb_container.target_cols)
        )
        schema.attach(test_data)
        logger.info("Legacy CatBoost predictions completed in %.2fs", time.perf_counter() - t0)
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
        model: LegacyPerHorizonCatBoostModel | None = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """Generate Legacy CatBoost quantile predictions and propagate them through DDLT."""
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        cb_container = model if model is not None else self.model
        if cb_container is None:
            raise ValueError("LegacyPerHorizonCatBoostForecaster has not been fitted yet.")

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
        """Persist the fitted :class:`LegacyPerHorizonCatBoostForecaster` bundle to ``out_dir``."""
        if self.model is None:
            raise ValueError("LegacyPerHorizonCatBoostForecaster has not been fitted yet.")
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
                "prefix": prefix,
            },
        )
        self.model.save(out_path, prefix=prefix)
        return out_path

    @classmethod
    def load(
        cls, out_dir: Path | str, prefix: str = "catboost"
    ) -> "LegacyPerHorizonCatBoostForecaster":
        """Restore a fitted :class:`LegacyPerHorizonCatBoostForecaster` from ``out_dir``."""
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        saved_prefix = meta.get("prefix", prefix)
        cb_model = LegacyPerHorizonCatBoostModel.load(out_path, prefix=saved_prefix)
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
        )
        forecaster.model = cb_model
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(cb_model.target_cols)
            forecaster.feature_cols_ = list(cb_model.feature_cols)
            forecaster.cat_feature_cols_ = list(cb_model.cat_feature_cols)
        return forecaster


# Convenient alias
LegacyCatBoostQuantileForecaster = LegacyPerHorizonCatBoostForecaster
