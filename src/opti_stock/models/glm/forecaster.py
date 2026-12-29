"""High-level `GLMForecaster` and standalone `train_glm` / `predict_glm` / `load_glm_model_data` helpers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd

from opti_stock.ddlt import DDLTCalculator
from opti_stock.distributions.discrete import DiscreteDistribution
from opti_stock.models.base import (
    ProbabilisticForecaster,
    _apply_ddlt_across_groups,
    register_forecaster,
)
from opti_stock.models.contracts import ForecastRepresentation, ForecastSchema
from opti_stock.models.glm.fitters import train_single_glm
from opti_stock.models.glm.kernels import (
    _hurdle_conditional_mean,
    _predict_glm_batch_numba,
)
from opti_stock.models.glm.model import GLMModel
from opti_stock.models.metrics import compute_forecasting_metrics

if TYPE_CHECKING:
    from opti_stock.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)


@register_forecaster("glm")
class GLMForecaster(ProbabilisticForecaster):
    """
    Grouped Poisson / Negative-Binomial GLM forecaster (standard or zero-hurdle) across multiple horizons.

    What it does
    ------------
    - **Training (`fit`)**:
      * When `hurdle=False` (default): Partitions the training panel by `train_groups + ["overdispersion"]`.
        Fits a Negative Binomial GLM (`model_type="nbinom"`) if `overdispersion == 1` or a Poisson GLM
        (`model_type="poisson"`) if `overdispersion == 0`.
      * When `hurdle=True`: Partitions the training panel by `train_groups + ["positive_overdispersion"]`,
        where `positive_overdispersion` is computed strictly on positive training observations (`demand > 0`).
        Fits a Zero-Hurdle Negative Binomial GLM (`model_type="hurdle_nbinom"`) if `positive_overdispersion == 1`
        or a Zero-Hurdle Poisson GLM (`model_type="hurdle_poisson"`) if `positive_overdispersion == 0`.
    - **Prediction (`predict`)**:
      * Standard GLM: Evaluates `target_t_plus_h_mu = exp(X @ beta)` and attaches `target_t_plus_h_alpha`.
      * Zero-Hurdle GLM: Evaluates hurdle probability `target_t_plus_h_pi = sigmoid(X @ gamma)`,
        untruncated count rate `target_t_plus_h_lambda = exp(X @ beta)`, `target_t_plus_h_alpha`,
        and unconditional expected value `target_t_plus_h_mu = pi * lambda / (1 - P_0(lambda, alpha))`.
    - **DDLT (`compute_ddlt`)**: Passes the predicted GLM parameter columns to
      `DDLTCalculator.from_glm_group`, which constructs truncated Poisson/NB2 or Zero-Hurdle
      Poisson/NB2 PMFs in compiled Numba log-space and convolves them over the lead-time distribution.
    """

    forecaster_type = "glm"

    def __init__(
        self,
        train_groups: tuple[str, ...] | list[str] | None = None,
        regularization_alpha: float | None = None,
        l1_wt: float = 0.0,
        restrict_future_leads: bool = False,
        hurdle: bool = False,
        velocity_tiers: bool | str = False,
        min_tier_pos_rows: int = 300,
        min_tier_series: int = 15,
        n_jobs: int = -1,
    ):
        super().__init__()
        self.train_groups = list(train_groups) if train_groups is not None else []
        self.regularization_alpha = regularization_alpha
        self.l1_wt = l1_wt
        self.restrict_future_leads = restrict_future_leads
        self.hurdle = bool(hurdle)
        self.velocity_tiers = velocity_tiers
        self.min_tier_pos_rows = int(min_tier_pos_rows)
        self.min_tier_series = int(min_tier_series)
        self.n_jobs = int(n_jobs)
        self.model_data: pd.DataFrame | None = None
        self.model: GLMModel | None = None

    def _has_hurdle_models(self, glm_container: GLMModel | None = None) -> bool:
        if self.hurdle:
            return True
        container = glm_container if glm_container is not None else self.model
        if container is None:
            return False
        return any(
            isinstance(m_dict, dict)
            and ("hurdle_coefficients" in m_dict or str(m_dict.get("model_type", "")).startswith("hurdle_"))
            for h_dict in container.models.values()
            for m_dict in h_dict.values()
        )

    def forecast_schema(
        self,
        target_cols: Sequence[str] | None = None,
        *,
        has_hurdle: bool | None = None,
    ) -> ForecastSchema:
        targets = (
            tuple(target_cols)
            if target_cols is not None
            else tuple(self.model.target_cols if self.model is not None else self.target_cols_)
        )
        use_hurdle = self._has_hurdle_models() if has_hurdle is None else bool(has_hurdle)
        rep = (
            ForecastRepresentation.PARAMETRIC_HURDLE
            if use_hurdle
            else ForecastRepresentation.PARAMETRIC_GLM
        )
        return ForecastSchema(
            target_cols=targets,
            representation=rep,
            forecaster_type=self.forecaster_type,
        )

    def _resolve_velocity_col(self) -> str | None:
        if not self.velocity_tiers:
            return None
        if isinstance(self.velocity_tiers, str):
            val = self.velocity_tiers.strip().lower()
            if val in ("demand_regime", "sbc", "syntetos_boylan"):
                return "demand_regime"
            if val in ("velocity_tier", "velocity", "true"):
                return "velocity_tier"
            if val in ("false", "none", ""):
                return None
            raise ValueError(
                f"Unsupported velocity_tiers='{self.velocity_tiers}'. "
                "Use False, True, 'velocity_tier', or 'demand_regime'."
            )
        return "velocity_tier"

    def _ensure_tier_and_dispersion_columns(self, ts: "DiscreteTimeSeries", needed_cols: list[str]) -> None:
        """Computes any missing `positive_overdispersion`, `velocity_tier`, or `demand_regime` columns on `ts.df` using post-first-sale history."""
        missing = [c for c in needed_cols if c not in ts.df.columns]
        if not missing or not ts.ts_id_cols:
            return
        from opti_stock.time_series import classify_demand_regimes

        src_df = (
            ts.raw_df
            if (hasattr(ts, "raw_df") and isinstance(ts.raw_df, pd.DataFrame) and not ts.raw_df.empty)
            else ts.df
        )
        if ts.var_col not in src_df.columns:
            return
        if ts.test_start_period is not None:
            train_slice = src_df[src_df[ts.period_col] < ts.test_start_period]
        elif "is_test" in src_df.columns:
            train_slice = src_df[src_df["is_test"] == 0]
        else:
            train_slice = src_df

        dec_src_col = f"{ts.var_col}_decensored"
        sbc_var_col = dec_src_col if dec_src_col in train_slice.columns else ts.var_col
        sbc_df = classify_demand_regimes(
            train_slice,
            ts_id_cols=ts.ts_id_cols,
            period_col=ts.period_col,
            var_col=sbc_var_col,
            freq=getattr(ts, "freq", "D"),
        )
        add_cols = [c for c in missing if c in sbc_df.columns]
        if add_cols:
            ts.df = pd.merge(ts.df, sbc_df[list(ts.ts_id_cols) + add_cols], on=list(ts.ts_id_cols), how="left")
            for int_col in ("overdispersion", "positive_overdispersion", "velocity_tier"):
                if int_col in add_cols:
                    ts.df[int_col] = ts.df[int_col].fillna(0).astype(int)
            if "demand_regime" in add_cols:
                ts.df["demand_regime"] = ts.df["demand_regime"].fillna(2).astype(int)

        if self.series_metadata_ is not None:
            new_meta_cols = [c for c in missing if c in ts.df.columns and c not in self.series_metadata_.columns]
            if new_meta_cols:
                meta_sub = ts.df[list(ts.ts_id_cols) + new_meta_cols].drop_duplicates(subset=list(ts.ts_id_cols))
                self.series_metadata_ = pd.merge(self.series_metadata_, meta_sub, on=list(ts.ts_id_cols), how="left")

    def _resolve_n_jobs(self, n_tasks: int) -> int:
        if n_tasks <= 1 or self.n_jobs == 1:
            return 1
        cpu_cnt = os.cpu_count() or 1
        if self.n_jobs <= 0:
            workers = max(1, cpu_cnt + 1 + self.n_jobs) if self.n_jobs < -1 else cpu_cnt
        else:
            workers = self.n_jobs
        return max(1, min(workers, n_tasks))

    def fit(self, ts: "DiscreteTimeSeries") -> pd.DataFrame:
        """
        Fits grouped multi-horizon Poisson / Negative Binomial GLMs (standard or zero-hurdle) on `ts`
        and returns the wide `model_data` DataFrame (while also storing `self.model: GLMModel`).
        """
        t0 = time.perf_counter()
        self._bind_training_context(ts)
        dispersion_col = "positive_overdispersion" if self.hurdle else "overdispersion"
        vel_col = self._resolve_velocity_col()

        needed_cols = [dispersion_col]
        if vel_col is not None:
            needed_cols.append(vel_col)
        for col in ("velocity_tier", "demand_regime"):
            if col in self.train_groups and col not in needed_cols:
                needed_cols.append(col)
        self._ensure_tier_and_dispersion_columns(ts, needed_cols)
        if dispersion_col not in ts.df.columns and "overdispersion" in ts.df.columns:
            dispersion_col = "overdispersion"

        partition_cols = list(self.train_groups)
        if vel_col is not None and vel_col not in partition_cols and vel_col in ts.df.columns:
            partition_cols.append(vel_col)
        if dispersion_col not in partition_cols:
            partition_cols.append(dispersion_col)

        train_df = ts.df[ts.df["is_test"] == 0] if ts.test_start_period is not None else ts.df
        groups_list = list(train_df.groupby(partition_cols, observed=True))
        n_groups = len(groups_list)
        n_horizons = len(ts.target_cols)
        n_tasks = n_groups * n_horizons
        workers = self._resolve_n_jobs(n_tasks)
        logger.info(
            "Starting %sGLM training across %d group(s) and %d horizon(s) (%d training rows, %d worker(s))...",
            "Hurdle " if self.hurdle else "",
            n_groups,
            n_horizons,
            len(train_df),
            workers,
        )

        horizon_feature_cols = {
            target: ts.get_features_for_horizon(target, restrict_future_leads=self.restrict_future_leads)
            for target in ts.target_cols
        }
        disp_idx = partition_cols.index(dispersion_col)
        primary_target = ts.target_cols[0]
        id_cols_present = [c for c in ts.ts_id_cols if c in train_df.columns]

        def _count_series(df_sub: pd.DataFrame) -> int:
            if not id_cols_present:
                return len(df_sub)
            if len(id_cols_present) == 1:
                return int(df_sub[id_cols_present[0]].nunique())
            return int(len(df_sub[id_cols_present].drop_duplicates()))

        parent_lookup: dict[tuple[Any, ...], tuple[pd.DataFrame, int, int]] = {}
        vel_idx: int | None = None
        if (
            vel_col is not None
            and vel_col in partition_cols
            and (self.min_tier_pos_rows > 0 or self.min_tier_series > 0)
            and len(partition_cols) > 1
        ):
            vel_idx = partition_cols.index(vel_col)
            parent_cols = [c for i, c in enumerate(partition_cols) if i != vel_idx]
            for p_name, p_df in train_df.groupby(parent_cols, observed=True):
                p_key = p_name if isinstance(p_name, tuple) else (p_name,)
                n_pos_p = int((p_df[primary_target].fillna(0.0).to_numpy(dtype=np.float64, copy=False) > 0.0).sum())
                n_ser_p = _count_series(p_df)
                parent_lookup[p_key] = (p_df, n_pos_p, n_ser_p)

        unique_tasks: list[tuple[tuple[Any, ...], pd.DataFrame, int, str, str]] = []
        task_targets_map: dict[tuple[Any, ...], list[int]] = {}
        group_rows: list[dict[str, Any]] = []
        n_pooled_subgroups = 0
        for g_idx, (group_name, group_df) in enumerate(groups_list):
            g_tuple = group_name if isinstance(group_name, tuple) else (group_name,)
            is_overdispersed = g_tuple[disp_idx]
            if self.hurdle:
                model_type = "hurdle_nbinom" if is_overdispersed == 1 else "hurdle_poisson"
            else:
                model_type = "nbinom" if is_overdispersed == 1 else "poisson"
            group_rows.append(dict(zip(partition_cols, g_tuple)))

            fit_df = group_df
            fit_group_id: tuple[Any, ...] = ("sub", *g_tuple)
            if vel_idx is not None:
                n_pos_sub = int(
                    (group_df[primary_target].fillna(0.0).to_numpy(dtype=np.float64, copy=False) > 0.0).sum()
                )
                n_ser_sub = _count_series(group_df) if self.min_tier_series > 0 else self.min_tier_series
                too_small = (self.min_tier_pos_rows > 0 and n_pos_sub < self.min_tier_pos_rows) or (
                    self.min_tier_series > 0 and n_ser_sub < self.min_tier_series
                )
                if too_small:
                    p_key = tuple(val for i, val in enumerate(g_tuple) if i != vel_idx)
                    p_entry = parent_lookup.get(p_key)
                    if p_entry is not None and (p_entry[1] > n_pos_sub or p_entry[2] > n_ser_sub):
                        fit_df = p_entry[0]
                        fit_group_id = ("parent", *p_key)
                        n_pooled_subgroups += 1

            for h_idx, target in enumerate(ts.target_cols, start=1):
                dedup_key = (*fit_group_id, target, model_type)
                if dedup_key not in task_targets_map:
                    task_targets_map[dedup_key] = [g_idx]
                    unique_tasks.append((dedup_key, fit_df, h_idx, target, model_type))
                else:
                    task_targets_map[dedup_key].append(g_idx)

        if n_pooled_subgroups > 0:
            logger.info(
                "Pooled %d/%d small %s subgroup(s) (min_pos=%d, min_series=%d) to parent %s models.",
                n_pooled_subgroups,
                n_groups,
                vel_col,
                self.min_tier_pos_rows,
                self.min_tier_series,
                [c for i, c in enumerate(partition_cols) if i != vel_idx],
            )
        workers = self._resolve_n_jobs(len(unique_tasks))

        def _fit_one_task(
            task: tuple[tuple[Any, ...], pd.DataFrame, int, str, str]
        ) -> tuple[tuple[Any, ...], str, dict[str, Any]]:
            dedup_key, g_df, h_idx, target, model_type = task
            h_t0 = time.perf_counter()
            h_features = horizon_feature_cols[target]
            display_group = dedup_key[1:-2]
            logger.debug(
                "Training %s GLM for group %s, horizon [%d/%d] (%s)...",
                model_type,
                display_group,
                h_idx,
                n_horizons,
                target,
            )
            effective_reg_alpha = (
                self.regularization_alpha
                if self.regularization_alpha is not None
                else 1e-3
            )
            model_dict, summary = train_single_glm(
                g_df,
                h_features,
                target,
                model_type,
                regularization_alpha=effective_reg_alpha,
                l1_wt=self.l1_wt,
                hurdle=self.hurdle,
            )
            if summary is not None:
                logger.debug("%s", summary)
            logger.debug(
                "Completed %s GLM for group %s, %s in %.2fs",
                model_type,
                display_group,
                target,
                time.perf_counter() - h_t0,
            )
            return dedup_key, target, model_dict

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                task_outputs = list(pool.map(_fit_one_task, unique_tasks))
        else:
            task_outputs = [_fit_one_task(t) for t in unique_tasks]

        for dedup_key, target, model_dict in task_outputs:
            for g_idx in task_targets_map[dedup_key]:
                group_rows[g_idx][target] = copy.deepcopy(model_dict)

        result_df = pd.DataFrame(group_rows)
        self.model_data = result_df
        self.model = GLMModel.from_dataframe(result_df, target_cols=list(ts.target_cols), feature_cols=list(ts.feature_cols))
        self.model.horizon_feature_cols = horizon_feature_cols
        logger.info("Finished %sGLM training in %.2fs", "Hurdle " if self.hurdle else "", time.perf_counter() - t0)
        return result_df

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: pd.DataFrame | GLMModel | None = None,
        period: Any = None,
        model_data: pd.DataFrame | GLMModel | None = None,
    ) -> pd.DataFrame:
        """
        Generates `<target>_mu` and `<target>_alpha` predictions (plus `<target>_pi` and
        `<target>_lambda` for zero-hurdle models) for every horizon in `target_cols`.

        Why string-keyed fallback lookup is included
        --------------------------------------------
        When a `GLMModel` is loaded from JSON (`glm_meta.json`), its group keys are tuples of
        strings (e.g., `('CA_1', '1')`), whereas an in-memory DataFrame may have integer or
        categorical group keys (e.g., `('CA_1', 1)`). Maintaining both `model_dict_map` and
        `str_model_dict_map` guarantees seamless group matching regardless of whether the
        model was just fitted in memory or loaded from disk.
        """
        t0 = time.perf_counter()
        if model is None:
            model = model_data  # backward-compatible alias
        model_data = model
        if isinstance(model_data, GLMModel):
            glm_container = model_data
            model_df = glm_container.to_dataframe()
        elif isinstance(model_data, pd.DataFrame):
            glm_container = GLMModel.from_dataframe(model_data)
            model_df = model_data
        elif self.model is not None:
            glm_container = self.model
            model_df = self.model_data if self.model_data is not None else glm_container.to_dataframe()
        elif self.model_data is not None:
            glm_container = GLMModel.from_dataframe(self.model_data)
            model_df = self.model_data
        else:
            raise ValueError("GLMForecaster has not been fitted yet.")

        test_data, target_cols, feature_cols, _ = self._resolve_inference_inputs(
            ts=ts,
            df=df,
            period=period,
            fallback_target_cols=glm_container.target_cols,
            fallback_feature_cols=glm_container.feature_cols,
        )
        train_groups = [col for col in model_df.columns if col not in target_cols]
        # Fallback if a standalone DataFrame was passed without dispersion or velocity/regime columns:
        if "positive_overdispersion" in train_groups and "positive_overdispersion" not in test_data.columns:
            if "overdispersion" in test_data.columns:
                test_data["positive_overdispersion"] = test_data["overdispersion"].fillna(0).astype(int)
            else:
                test_data["positive_overdispersion"] = 0
        if "overdispersion" in train_groups and "overdispersion" not in test_data.columns:
            if "positive_overdispersion" in test_data.columns:
                test_data["overdispersion"] = test_data["positive_overdispersion"].fillna(0).astype(int)
            else:
                test_data["overdispersion"] = 0
        for tier_col in ("velocity_tier", "demand_regime"):
            if tier_col in train_groups and tier_col not in test_data.columns:
                test_data[tier_col] = 0

        has_hurdle = self.hurdle or any(
            isinstance(m_dict, dict)
            and ("hurdle_coefficients" in m_dict or str(m_dict.get("model_type", "")).startswith("hurdle_"))
            for h_dict in glm_container.models.values()
            for m_dict in h_dict.values()
        )
        logger.info("Generating GLM predictions for %d rows across %d horizons...", len(test_data), len(target_cols))

        model_dict_map = model_df.set_index(train_groups).to_dict(orient="index")
        # Also prepare string-keyed fallback map so loaded JSON models match categorical/int columns seamlessly:
        str_model_dict_map = {
            (tuple(str(x) for x in k) if isinstance(k, tuple) else str(k)): v
            for k, v in model_dict_map.items()
        }

        def _lookup_group_model(group_keys: Any) -> dict[str, Any] | None:
            lookup_key = group_keys[0] if isinstance(group_keys, tuple) and len(group_keys) == 1 else group_keys
            row_models = model_dict_map.get(lookup_key)
            if row_models is not None:
                return row_models
            str_key = tuple(str(x) for x in group_keys) if isinstance(group_keys, tuple) else str(group_keys)
            if isinstance(str_key, tuple) and len(str_key) == 1:
                str_key = str_key[0]
            row_models = str_model_dict_map.get(str_key)
            if row_models is not None:
                return row_models
            if not isinstance(group_keys, tuple) or len(group_keys) < 2:
                return None

            # Fallback 1: flip trailing overdispersion / positive_overdispersion flag (0 <-> 1)
            if train_groups and train_groups[-1] in ("overdispersion", "positive_overdispersion"):
                try:
                    alt_flag = 1 - int(group_keys[-1])
                    alt_key = (*group_keys[:-1], alt_flag)
                    row_models = model_dict_map.get(alt_key) or str_model_dict_map.get(tuple(str(x) for x in alt_key))
                    if row_models is not None:
                        return row_models
                except (ValueError, TypeError):
                    pass

            # Fallback 2: if velocity_tier or demand_regime is in train_groups and a specific tier
            # was unseen in training for this parent group, match the nearest available tier:
            tier_indices = [i for i, col in enumerate(train_groups) if col in ("velocity_tier", "demand_regime")]
            if tier_indices:
                t_idx = tier_indices[-1]
                for candidate_tier in (1, 0, 2, 3):
                    cand_list = list(group_keys)
                    cand_list[t_idx] = candidate_tier
                    cand_key = tuple(cand_list)
                    row_models = model_dict_map.get(cand_key) or str_model_dict_map.get(tuple(str(x) for x in cand_key))
                    if row_models is not None:
                        return row_models
                    if train_groups[-1] in ("overdispersion", "positive_overdispersion"):
                        try:
                            cand_list[-1] = 1 - int(group_keys[-1])
                            cand_alt = tuple(cand_list)
                            row_models = model_dict_map.get(cand_alt) or str_model_dict_map.get(
                                tuple(str(x) for x in cand_alt)
                            )
                            if row_models is not None:
                                return row_models
                        except (ValueError, TypeError):
                            pass
            return None

        present_features = [c for c in feature_cols if c in test_data.columns]
        feat_to_idx = {f: idx for idx, f in enumerate(present_features)}
        n_rows = len(test_data)
        n_feats = len(present_features)
        n_horizons = len(target_cols)

        if n_rows > 0:
            X_mat = (
                np.ascontiguousarray(test_data[present_features].fillna(0.0).to_numpy(dtype=np.float64))
                if n_feats > 0
                else np.empty((n_rows, 0), dtype=np.float64)
            )
            row_group_id = np.full(n_rows, -1, dtype=np.int64)
            grouped_indices = test_data.groupby(train_groups, observed=True).indices
            matched_models: list[dict[str, Any]] = []

            for group_keys, pos_indices in grouped_indices.items():
                row_models = _lookup_group_model(group_keys)
                if row_models is None:
                    lookup_key = (
                        group_keys[0] if isinstance(group_keys, tuple) and len(group_keys) == 1 else group_keys
                    )
                    logger.warning("No trained GLM found for group %s; skipping %d rows", lookup_key, len(pos_indices))
                    continue
                g_id = len(matched_models)
                matched_models.append(row_models)
                row_group_id[pos_indices] = g_id

            n_groups = max(len(matched_models), 1)
            count_intercepts = np.zeros((n_groups, n_horizons), dtype=np.float64)
            count_weights = np.zeros((n_groups, n_horizons, n_feats), dtype=np.float64)
            hurdle_intercepts = np.zeros((n_groups, n_horizons), dtype=np.float64)
            hurdle_weights = np.zeros((n_groups, n_horizons, n_feats), dtype=np.float64)
            alphas = np.full((n_groups, n_horizons), np.nan, dtype=np.float64)
            is_hurdle_mat = np.zeros((n_groups, n_horizons), dtype=np.uint8)
            valid_model_mat = np.zeros((n_groups, n_horizons), dtype=np.uint8)

            for g_id, row_models in enumerate(matched_models):
                for h_idx, target in enumerate(target_cols):
                    model_dict = row_models.get(target)
                    if not isinstance(model_dict, dict) or "coefficients" not in model_dict:
                        continue
                    valid_model_mat[g_id, h_idx] = 1
                    coefs = model_dict["coefficients"]
                    count_intercepts[g_id, h_idx] = float(coefs.get("Intercept", 0.0))
                    for f_name, f_val in coefs.items():
                        if f_name != "Intercept":
                            f_idx = feat_to_idx.get(f_name)
                            if f_idx is not None and f_val:
                                count_weights[g_id, h_idx, f_idx] = float(f_val)

                    alpha_val = model_dict.get("alpha", coefs.get("alpha", np.nan))
                    if alpha_val is not None and np.isfinite(alpha_val):
                        alphas[g_id, h_idx] = float(alpha_val)

                    if "hurdle_coefficients" in model_dict or str(model_dict.get("model_type", "")).startswith(
                        "hurdle_"
                    ):
                        is_hurdle_mat[g_id, h_idx] = 1
                        h_coefs = model_dict.get("hurdle_coefficients", {"Intercept": 0.0})
                        hurdle_intercepts[g_id, h_idx] = float(h_coefs.get("Intercept", 0.0))
                        for f_name, f_val in h_coefs.items():
                            if f_name != "Intercept":
                                f_idx = feat_to_idx.get(f_name)
                                if f_idx is not None and f_val:
                                    hurdle_weights[g_id, h_idx, f_idx] = float(f_val)

            mu_out, alpha_out, pi_out, lam_out = _predict_glm_batch_numba(
                X_mat,
                row_group_id,
                count_intercepts,
                count_weights,
                hurdle_intercepts,
                hurdle_weights,
                alphas,
                is_hurdle_mat,
                valid_model_mat,
                has_hurdle,
            )

            for h_idx, target in enumerate(target_cols):
                if has_hurdle:
                    test_data[f"{target}_pi"] = pi_out[:, h_idx]
                    test_data[f"{target}_lambda"] = lam_out[:, h_idx]
                test_data[f"{target}_mu"] = mu_out[:, h_idx]
                test_data[f"{target}_alpha"] = alpha_out[:, h_idx]
        else:
            for target in target_cols:
                if has_hurdle:
                    test_data[f"{target}_pi"] = np.nan
                    test_data[f"{target}_lambda"] = np.nan
                test_data[f"{target}_mu"] = np.nan
                test_data[f"{target}_alpha"] = np.nan

        schema = self.forecast_schema(target_cols=target_cols, has_hurdle=has_hurdle)
        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(target_cols))
        schema.attach(test_data)
        logger.info("GLM predictions completed in %.2fs", time.perf_counter() - t0)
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
        model: pd.DataFrame | GLMModel | None = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
        model_data: pd.DataFrame | GLMModel | None = None,
    ) -> pd.DataFrame:
        """
        Generates GLM predictions and propagates them through `DDLTCalculator.from_glm_group`
        across all `lead_time_keys` groups.
        """
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        expected_targets = self.model.target_cols if self.model is not None else self.target_cols_
        schema = self.forecast_schema(target_cols=expected_targets)
        if df is not None and period is None and schema.has_predictions(df):
            predictions = df.copy()
        else:
            predictions = self.predict(ts, df=df, model=model if model is not None else model_data, period=period)
        _, target_cols, _, period_col = self._resolve_inference_inputs(
            ts=ts,
            df=predictions,
            fallback_target_cols=self.model.target_cols if self.model is not None else None,
        )
        return _apply_ddlt_across_groups(
            predictions=predictions,
            lead_time=lead_time,
            lead_time_keys=lead_time_keys,
            service_levels=service_levels,
            return_distribution=return_distribution,
            group_fn=lambda gdf, lt_distr: DDLTCalculator(
                lt_distr, cycle_time, max_service_level=max_service_level
            ).from_glm_group(
                gdf,
                lt_distr,
                target_cols,
                return_distribution=return_distribution,
                pred_first_period=eff_first,
                period_col=period_col,
            ),
        )

    def save(self, out_dir: Path | str, prefix: str = "glm") -> Path:
        """Persists the fitted `GLMForecaster` bundle (`forecaster_meta.json`, `feature_spec.json`, `series_metadata.csv`, and `glm_meta.json`) to `out_dir`."""
        if self.model is None and self.model_data is not None:
            self.model = GLMModel.from_dataframe(self.model_data, self.target_cols_, self.feature_cols_)
        if self.model is None:
            raise ValueError("GLMForecaster has not been fitted yet.")
        out_path = Path(out_dir)
        self._save_base_context(
            out_path,
            extra_meta={
                "train_groups": self.train_groups,
                "regularization_alpha": self.regularization_alpha,
                "l1_wt": self.l1_wt,
                "restrict_future_leads": self.restrict_future_leads,
                "hurdle": self.hurdle,
                "velocity_tiers": self.velocity_tiers,
                "min_tier_pos_rows": self.min_tier_pos_rows,
                "min_tier_series": self.min_tier_series,
                "prefix": prefix,
            },
        )
        self.model.save(out_path, prefix=prefix)
        return out_path

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "glm") -> "GLMForecaster":
        """Restores a fitted `GLMForecaster` from `out_dir`."""
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        saved_prefix = meta.get("prefix", prefix)
        glm_model = GLMModel.load(out_path, prefix=saved_prefix)
        inferred_hurdle = any(
            isinstance(m_dict, dict)
            and ("hurdle_coefficients" in m_dict or str(m_dict.get("model_type", "")).startswith("hurdle_"))
            for h_dict in glm_model.models.values()
            for m_dict in h_dict.values()
        )
        inferred_vel: bool | str = False
        if "demand_regime" in glm_model.train_groups:
            inferred_vel = "demand_regime"
        elif "velocity_tier" in glm_model.train_groups:
            inferred_vel = True
        forecaster = cls(
            train_groups=meta.get(
                "train_groups",
                [
                    c
                    for c in glm_model.train_groups
                    if c not in ("overdispersion", "positive_overdispersion", "velocity_tier", "demand_regime")
                ],
            ),
            regularization_alpha=meta.get("regularization_alpha"),
            l1_wt=float(meta.get("l1_wt", 0.0)),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            hurdle=bool(meta.get("hurdle", inferred_hurdle)),
            velocity_tiers=meta.get("velocity_tiers", inferred_vel),
            min_tier_pos_rows=int(meta.get("min_tier_pos_rows", 300)),
            min_tier_series=int(meta.get("min_tier_series", 15)),
        )
        forecaster.model = glm_model
        forecaster.model_data = glm_model.to_dataframe()
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(glm_model.target_cols)
            forecaster.feature_cols_ = list(glm_model.feature_cols)
        return forecaster

def train_glm(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str = "nbinom",
    hurdle: bool = False,
) -> tuple[dict[str, Any], Any]:
    """
    Standalone single-horizon GLM fitting helper wrapping :func:`train_single_glm`.
    """
    return train_single_glm(df, feature_cols, target_col, model_type, hurdle=hurdle)

def predict_glm(
    model_data: dict[str, Any],
    feature_dict: dict[str, Any] | pd.Series,
) -> tuple[float, float | None]:
    """
    Computes the expected value (`mu`) and dispersion parameter (`alpha`) for a single
    observation using trained GLM coefficients (standard or zero-hurdle).
    """
    coefficients = model_data["coefficients"]
    z = coefficients.get("Intercept", 0.0)
    for feature_name, coef_value in coefficients.items():
        if feature_name != "Intercept":
            z += feature_dict.get(feature_name, 0.0) * coef_value
    lam = float(np.exp(np.clip(z, -50.0, 50.0)))
    alpha = model_data.get("alpha", np.nan)
    if "hurdle_coefficients" in model_data or str(model_data.get("model_type", "")).startswith("hurdle_"):
        h_coefs = model_data.get("hurdle_coefficients", {"Intercept": 0.0})
        z_h = h_coefs.get("Intercept", 0.0)
        for feature_name, coef_value in h_coefs.items():
            if feature_name != "Intercept":
                z_h += feature_dict.get(feature_name, 0.0) * coef_value
        pi = float(1.0 / (1.0 + np.exp(-np.clip(z_h, -50.0, 50.0))))
        mu = float(pi * _hurdle_conditional_mean(lam, alpha))
    else:
        mu = lam
    return mu, alpha

def load_glm_model_data(file_name: str | Path) -> pd.DataFrame:
    """
    Loads a saved GLM model DataFrame from CSV and parses serialized horizon dictionaries.
    """
    from opti_stock.time_series import _parse_serialized_dict

    df = pd.read_csv(file_name)
    for col in df.columns:
        if col.startswith("target"):
            df[col] = df[col].apply(_parse_serialized_dict)
    return df
