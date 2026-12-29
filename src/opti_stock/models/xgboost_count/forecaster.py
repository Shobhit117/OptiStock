"""High-level `XGBoostCountForecaster` and `XGBoostHurdleForecaster`."""
from __future__ import annotations

from bisect import bisect_right
import gc
import json
import logging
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
from opti_stock.models.catboost_count import (
    _ALL_KEY,
    _MIN_COND_MEAN,
    _group_key_str,
    _regime_str,
    fit_nb2_alpha,
    fit_ztnb2_alpha,
    zt_lambda_from_conditional_mean,
)
from opti_stock.models.catboost_quantile import (
    HorizonStackSpec,
    build_stacked_horizon_frame,
    stacked_fit_valid_indices,
)
from opti_stock.models.contracts import ForecastRepresentation, ForecastSchema
from opti_stock.models.metrics import compute_forecasting_metrics
from opti_stock.models.xgboost_count.model import XGBoostCountModel
from opti_stock.models.xgboost_count.stages import (
    DEFAULT_XGBOOST_COUNT_PARAMS,
    SUPPORTED_COUNT_MEAN_OBJECTIVES,
    XGBoostStageBundle,
    _fit_xgboost_stage,
    _normalize_xgboost_stage_params,
    _predict_xgboost_stage,
)
from opti_stock.models.xgboost_quantile import resolve_xgboost_device

if TYPE_CHECKING:
    from opti_stock.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)


@register_forecaster("xgboost_count")
class XGBoostCountForecaster(ProbabilisticForecaster):
    """
    GPU/CPU Single Global Multi-Horizon Parametric Count & Zero-Hurdle XGBoost Forecaster.

    Supports all four count / hurdle combinations on both ``device="cuda"`` and ``device="cpu"``:
    - ``hurdle=False, distribution="poisson"`` : single-stage Poisson count GBT.
    - ``hurdle=False, distribution="nbinom"``  : single-stage Negative Binomial (NB2) count GBT.
    - ``hurdle=True,  distribution="poisson"`` : two-stage Zero-Hurdle (Logit + Zero-Truncated Poisson) GBT.
    - ``hurdle=True,  distribution="nbinom"``  : combined Zero-Hurdle + Zero-Truncated NB2 GBT.

    Parameters
    ----------
    distribution : {"nbinom", "poisson"}, default "nbinom"
        Parametric count family. ``"poisson"`` fixes ``alpha = 0``; ``"nbinom"`` estimates NB2 /
        ZTNB2 dispersion ``alpha`` on the temporally held-out validation window.
    hurdle : bool, default False
        When ``True``, fits Stage 1 ``binary:logistic`` occurrence ``pi(x, h) = P(Y > 0)`` on all
        rows and Stage 2 positive conditional mean ``m(x, h) = E[Y | Y > 0]`` on ``Y >= 1`` rows,
        inverting into exact Zero-Truncated Poisson / NB2 parameters ``(pi, lambda, alpha)``.
    mean_objective : {"count:poisson", "reg:tweedie"}, default "count:poisson"
        Proper conditional-mean scoring objective used for the ``"mean"`` (or ``"positive"``) stage.
    xgboost_params : dict, optional
        Shared XGBoost parameters (``device="auto"`` uses CUDA when available and CPU otherwise;
        pass ``{"device": "cpu"}`` or ``{"device": "cuda"}`` to force a backend).
    zero_xgboost_params, positive_xgboost_params : dict, optional
        Optional stage-specific overrides merged on top of ``xgboost_params`` when ``hurdle=True``.
    """

    forecaster_type = "xgboost_count"
    _default_prefix = "xgboost_count"

    def __init__(
        self,
        distribution: str = "nbinom",
        hurdle: bool = False,
        mean_objective: str = "count:poisson",
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        xgboost_params: dict[str, Any] | None = None,
        zero_xgboost_params: dict[str, Any] | None = None,
        positive_xgboost_params: dict[str, Any] | None = None,
        restrict_future_leads: bool = False,
        velocity_tiers: bool | str = False,
        stacked_zero_subsample_frac: float = 0.25,
        horizon_subsample_frac: float = 1.0,
        anchor_col: str | None = "auto",
        alpha_horizon_edges: tuple[int, ...] = (0, 1, 4, 8),
        alpha_group_col: str | None = "demand_regime",
        min_alpha_rows: int = 200,
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ):
        super().__init__()
        dist = str(distribution).strip().lower()
        if dist in ("nb", "nb2", "negbin", "negative_binomial"):
            dist = "nbinom"
        if dist not in ("poisson", "nbinom"):
            raise ValueError(f"distribution must be 'poisson' or 'nbinom', got {distribution!r}.")
        if mean_objective not in SUPPORTED_COUNT_MEAN_OBJECTIVES:
            raise ValueError(
                f"mean_objective must be one of {list(SUPPORTED_COUNT_MEAN_OBJECTIVES)}, got {mean_objective!r}."
            )
        for name, val in (
            ("stacked_zero_subsample_frac", stacked_zero_subsample_frac),
            ("horizon_subsample_frac", horizon_subsample_frac),
        ):
            if not (0.0 < float(val) <= 1.0):
                raise ValueError(f"{name} must be in (0.0, 1.0], got {val}.")

        edges = sorted({int(e) for e in alpha_horizon_edges} | {0})
        eff_valid = int(num_valid_days) if num_valid_days is not None else int(num_valid_periods)
        eff_max_train = max_train_days if max_train_days is not None else max_train_periods

        self.distribution = dist
        self.hurdle = bool(hurdle)
        self.mean_objective = str(mean_objective)
        self.train_groups = list(train_groups) if train_groups else []
        self.extra_cat_cols = tuple(extra_cat_cols)
        self.num_valid_periods = eff_valid
        self.num_valid_days = eff_valid
        self.max_train_periods = eff_max_train
        self.max_train_days = eff_max_train
        self.xgboost_params = xgboost_params
        self.zero_xgboost_params = zero_xgboost_params
        self.positive_xgboost_params = positive_xgboost_params
        self.restrict_future_leads = bool(restrict_future_leads)
        self.velocity_tiers = velocity_tiers
        self.stacked_zero_subsample_frac = float(stacked_zero_subsample_frac)
        self.horizon_subsample_frac = float(horizon_subsample_frac)
        self.anchor_col = anchor_col
        self.alpha_horizon_edges = tuple(edges)
        self.alpha_group_col = alpha_group_col
        self.min_alpha_rows = int(min_alpha_rows)
        self.model: XGBoostCountModel | None = None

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
            raise ValueError(f"Unsupported velocity_tiers={self.velocity_tiers!r}.")
        return "velocity_tier"

    def forecast_schema(
        self,
        target_cols: Sequence[str] | None = None,
        *,
        hurdle: bool | None = None,
    ) -> ForecastSchema:
        targets = (
            tuple(target_cols)
            if target_cols is not None
            else tuple(self.model.target_cols if self.model is not None else self.target_cols_)
        )
        use_hurdle = (self.model.hurdle if self.model is not None else self.hurdle) if hurdle is None else bool(hurdle)
        return ForecastSchema(
            target_cols=targets,
            representation=(
                ForecastRepresentation.PARAMETRIC_HURDLE
                if use_hurdle
                else ForecastRepresentation.PARAMETRIC_GLM
            ),
            forecaster_type=self.forecaster_type,
        )

    def _bucket_of(self, h: int) -> int:
        return bisect_right(self.alpha_horizon_edges, int(h)) - 1

    def _estimate_alpha_table(
        self,
        y: np.ndarray,
        pred: np.ndarray,
        w: np.ndarray | None,
        h_arr: np.ndarray,
        regimes: np.ndarray | None,
        target_offsets: list[int],
        zero_truncated: bool,
    ) -> dict[str, list[float]]:
        """Dispersion per ``(regime, horizon bucket)`` with hierarchical fallback to pooled estimates."""
        fit_fn = fit_ztnb2_alpha if zero_truncated else fit_nb2_alpha
        n_h = len(target_offsets)
        if self.distribution == "poisson":
            table = {_ALL_KEY: [0.0] * n_h}
            if regimes is not None:
                for r in np.unique(regimes):
                    table[str(r)] = [0.0] * n_h
            return table

        buckets = (
            np.array([self._bucket_of(int(h)) for h in h_arr], dtype=np.int64)
            if len(h_arr)
            else np.empty(0, np.int64)
        )
        w_arr = np.ones_like(y) if w is None else w
        overall = fit_fn(y, pred, w_arr, min_rows=max(30, self.min_alpha_rows // 4))
        if overall is None:
            overall = 0.5
            logger.warning("Too few rows to estimate dispersion; using default alpha=%.2f", overall)

        def _per_bucket(mask: np.ndarray, parent: dict[int, float] | None) -> dict[int, float]:
            out: dict[int, float] = {}
            for b in range(len(self.alpha_horizon_edges)):
                mb = mask & (buckets == b)
                est = fit_fn(y[mb], pred[mb], w_arr[mb], min_rows=self.min_alpha_rows) if mb.any() else None
                out[b] = est if est is not None else (parent[b] if parent is not None else overall)
            return out

        all_mask = np.ones(len(y), dtype=bool)
        pooled = _per_bucket(all_mask, None)
        table = {_ALL_KEY: [float(pooled[self._bucket_of(h)]) for h in target_offsets]}
        if regimes is not None:
            for r in np.unique(regimes):
                reg_b = _per_bucket(regimes == r, pooled)
                table[str(r)] = [float(reg_b[self._bucket_of(h)]) for h in target_offsets]
        return table

    def _stage_params(self, stage: str) -> dict[str, Any] | None:
        base = dict(self.xgboost_params) if self.xgboost_params else {}
        if stage == "zero" and self.zero_xgboost_params:
            base.update(self.zero_xgboost_params)
        elif stage == "positive" and self.positive_xgboost_params:
            base.update(self.positive_xgboost_params)
        return base or None

    def fit(self, ts: "DiscreteTimeSeries") -> XGBoostCountModel:
        """Fit stacked global multi-horizon XGBoost stage(s) and estimate held-out dispersions."""
        t0 = time.perf_counter()
        self._bind_training_context(ts)
        partition_cols = list(self.train_groups)
        vel_col = self._resolve_velocity_col()
        if vel_col is not None and vel_col not in partition_cols and vel_col in ts.df.columns:
            partition_cols.append(vel_col)
        redundant_cats = {"demand_regime_name"} if "demand_regime" in partition_cols else set()
        extra_cats = [
            c
            for c in self.extra_cat_cols
            if c in ts.df.columns and c not in partition_cols and c not in redundant_cats
        ]
        cat_cols = list(dict.fromkeys(list(ts.categorical_feature_cols) + extra_cats))
        feature_cols = [c for c in ts.feature_cols if c not in cat_cols]
        self.feature_cols_ = list(feature_cols)
        self.cat_feature_cols_ = list(cat_cols)

        stack_spec = HorizonStackSpec.from_time_series(
            ts, feature_cols=feature_cols, cat_cols=cat_cols, restrict_future_leads=self.restrict_future_leads
        )
        s_num, s_cat = stack_spec.stacked_num_cols, stack_spec.stacked_cat_cols
        anchor_is_log1p = bool(getattr(ts.feature_spec, "apply_log_transformation", True))
        regime_col = self.alpha_group_col if (self.alpha_group_col and self.alpha_group_col in ts.df.columns) else None

        result = XGBoostCountModel(
            target_cols=list(ts.target_cols),
            feature_cols=feature_cols,
            cat_feature_cols=cat_cols,
            stack_spec=stack_spec,
            distribution=self.distribution,
            hurdle=self.hurdle,
            mean_objective=self.mean_objective,
            train_groups=partition_cols,
            alpha_group_col=regime_col,
        )

        test_start_pos = len(ts.periods) if ts.test_start_period is None else ts.periods.index(ts.test_start_period)
        period_pos = ts._period_positions(ts.df)
        mask = ts.df["is_test"] == 0
        if self.max_train_periods is not None:
            mask &= period_pos >= test_start_pos - self.num_valid_periods - self.max_train_periods
        train_df = ts.df[mask]
        train_pos = period_pos[mask]
        groups = list(train_df.groupby(partition_cols, observed=True)) if partition_cols else [((), train_df)]

        raw_params = self.xgboost_params or {}
        resolved_device = resolve_xgboost_device(raw_params.get("device", raw_params.get("task_type", "auto")))
        base_seed = int(raw_params.get("seed", raw_params.get("random_seed", 42)))
        logger.info(
            "Starting XGBoost count training (device=%s, distribution=%s, hurdle=%s, mean_objective=%s, %d group(s), %d horizons)...",
            resolved_device,
            self.distribution,
            self.hurdle,
            self.mean_objective,
            len(groups),
            len(ts.target_cols),
        )

        for group_values, group_df in groups:
            g_t0 = time.perf_counter()
            key = XGBoostCountModel.group_key(group_values) if partition_cols else ()
            gkey = _group_key_str(key)
            group_pos_arr = train_pos.loc[group_df.index].to_numpy(dtype=np.int64, copy=False)
            fit_idx, fit_ws, val_idx = stacked_fit_valid_indices(
                group_df,
                group_pos_arr,
                stack_spec,
                test_start_pos,
                self.num_valid_periods,
                stacked_zero_subsample_frac=self.stacked_zero_subsample_frac,
                horizon_subsample_frac=self.horizon_subsample_frac,
                base_seed=base_seed,
            )
            X_tr, y_tr, w_tr = build_stacked_horizon_frame(
                group_df, stack_spec, fit_idx, include_targets=True, weight_scales_per_horizon=fit_ws
            )
            X_va, y_va, w_va = (
                build_stacked_horizon_frame(group_df, stack_spec, val_idx, include_targets=True)
                if self.num_valid_periods > 0
                else (pd.DataFrame(), np.empty(0, dtype=np.float64), None)
            )
            assert y_tr is not None
            has_val = X_va is not None and y_va is not None and len(X_va) > 0
            if not has_val:
                logger.warning("No validation pairs for group %s; dispersion will be estimated in-sample.", key or "(all)")

            if regime_col is not None:
                reg_vals = group_df[regime_col].map(_regime_str).to_numpy(dtype=object)
                reg_va = np.concatenate([reg_vals[i] for i in val_idx]) if has_val else None
                reg_tr = np.concatenate([reg_vals[i] for i in fit_idx])
            else:
                reg_va = reg_tr = None

            stages: dict[str, XGBoostStageBundle] = {}
            consts: dict[str, float] = {}

            if not self.hurdle:
                m_mean = _fit_xgboost_stage(
                    stage="mean",
                    objective=self.mean_objective,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    w_tr=w_tr,
                    X_va=X_va if has_val else None,
                    y_va=y_va if has_val else None,
                    w_va=w_va if has_val else None,
                    num_cols=s_num,
                    cat_cols=s_cat,
                    params=self._stage_params("mean"),
                    anchor_col=self.anchor_col,
                    anchor_is_log1p=anchor_is_log1p,
                )
                stages["mean"] = m_mean
                if has_val and y_va is not None:
                    a_X, a_y, a_w, a_r = X_va, y_va, w_va, reg_va
                else:
                    a_X, a_y, a_w, a_r = X_tr, y_tr, w_tr, reg_tr
                a_pred = _predict_xgboost_stage(m_mean, a_X, s_num, s_cat)
                alpha_tab = self._estimate_alpha_table(
                    a_y, a_pred, a_w, a_X["horizon"].to_numpy(), a_r, stack_spec.target_offsets, zero_truncated=False
                )
            else:
                y_bin_tr = np.where(y_tr >= 1.0, 1.0, np.clip(y_tr, 0.0, 1.0)).astype(np.float32)
                if len(y_bin_tr) == 0 or float(y_bin_tr.min()) == float(y_bin_tr.max()):
                    consts["pi"] = float(y_bin_tr[0]) if len(y_bin_tr) else 0.0
                else:
                    y_bin_va = (
                        np.where(y_va >= 1.0, 1.0, np.clip(y_va, 0.0, 1.0)).astype(np.float32)
                        if (has_val and y_va is not None)
                        else None
                    )
                    stages["zero"] = _fit_xgboost_stage(
                        stage="zero",
                        objective="binary:logistic",
                        X_tr=X_tr,
                        y_tr=y_bin_tr,
                        w_tr=w_tr,
                        X_va=X_va if has_val else None,
                        y_va=y_bin_va,
                        w_va=w_va if has_val else None,
                        num_cols=s_num,
                        cat_cols=s_cat,
                        params=self._stage_params("zero"),
                        anchor_col=self.anchor_col,
                        anchor_is_log1p=anchor_is_log1p,
                    )

                pos_tr = y_tr >= 1.0 - 1e-6
                pos_va = (y_va >= 1.0 - 1e-6) if (has_val and y_va is not None) else np.zeros(0, dtype=bool)
                if int(pos_tr.sum()) < 20:
                    w_pos_tr = w_tr[pos_tr] if (w_tr is not None and pos_tr.any()) else None
                    if pos_tr.any():
                        consts["pos_mean"] = max(
                            float(np.average(y_tr[pos_tr], weights=w_pos_tr)),
                            _MIN_COND_MEAN,
                        )
                    else:
                        consts["pos_mean"] = _MIN_COND_MEAN
                    m_pos = None
                else:
                    m_pos = _fit_xgboost_stage(
                        stage="positive",
                        objective=self.mean_objective,
                        X_tr=X_tr.loc[pos_tr].reset_index(drop=True),
                        y_tr=y_tr[pos_tr],
                        w_tr=None if w_tr is None else w_tr[pos_tr],
                        X_va=X_va.loc[pos_va].reset_index(drop=True) if pos_va.any() else None,
                        y_va=y_va[pos_va] if (y_va is not None and pos_va.any()) else None,
                        w_va=None if (w_va is None or not pos_va.any()) else w_va[pos_va],
                        num_cols=s_num,
                        cat_cols=s_cat,
                        params=self._stage_params("positive"),
                        anchor_col=self.anchor_col,
                        anchor_is_log1p=anchor_is_log1p,
                    )
                    stages["positive"] = m_pos

                use_val = has_val and y_va is not None and int(pos_va.sum()) >= 30
                if use_val and y_va is not None:
                    a_X, a_y = X_va.loc[pos_va].reset_index(drop=True), y_va[pos_va]
                    a_w = None if w_va is None else w_va[pos_va]
                    a_r = None if reg_va is None else reg_va[pos_va]
                else:
                    a_X, a_y = X_tr.loc[pos_tr].reset_index(drop=True), y_tr[pos_tr]
                    a_w = None if w_tr is None else w_tr[pos_tr]
                    a_r = None if reg_tr is None else reg_tr[pos_tr]

                a_pred = (
                    _predict_xgboost_stage(m_pos, a_X, s_num, s_cat)
                    if m_pos is not None and len(a_X) > 0
                    else np.full(len(a_y), consts.get("pos_mean", _MIN_COND_MEAN))
                )
                alpha_tab = self._estimate_alpha_table(
                    a_y,
                    a_pred,
                    a_w,
                    a_X["horizon"].to_numpy() if len(a_X) > 0 else np.empty(0, dtype=np.float32),
                    a_r,
                    stack_spec.target_offsets,
                    zero_truncated=True,
                )

            del X_tr, y_tr, w_tr, X_va, y_va, w_va
            gc.collect()

            result.models[key] = stages
            result.alpha_table[gkey] = alpha_tab
            if consts:
                result.constants[gkey] = consts
            logger.info(
                "Completed XGBoost count group %s in %.2fs (pooled alpha per horizon=%s)",
                key or "(all)",
                time.perf_counter() - g_t0,
                np.round(alpha_tab[_ALL_KEY], 3).tolist(),
            )

        self.model = result
        logger.info("Finished XGBoost count training in %.2fs", time.perf_counter() - t0)
        return result

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: XGBoostCountModel | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """Predict ``<target>_mu`` / ``<target>_alpha`` (plus ``<target>_pi`` / ``<target>_lambda`` when ``hurdle=True``)."""
        t0 = time.perf_counter()
        cm = model if model is not None else self.model
        if cm is None:
            raise ValueError(f"{type(self).__name__} has not been fitted yet.")
        test_data, target_cols, _, _ = self._resolve_inference_inputs(
            ts=ts, df=df, period=period, fallback_target_cols=cm.target_cols, fallback_feature_cols=cm.feature_cols
        )
        for tier_col in ("velocity_tier", "demand_regime"):
            if tier_col in cm.train_groups and tier_col not in test_data.columns:
                test_data[tier_col] = 2 if tier_col == "demand_regime" else 0

        spec = cm.stack_spec
        n, n_h = len(test_data), len(spec.target_cols)
        mu = np.full((n, n_h), np.nan)
        alpha = np.full((n, n_h), np.nan)
        pi = np.full((n, n_h), np.nan)
        lam = np.full((n, n_h), np.nan)
        s_num, s_cat = spec.stacked_num_cols, spec.stacked_cat_cols

        if n > 0:
            groups = (
                test_data.groupby(cm.train_groups, observed=True).indices if cm.train_groups else {(): np.arange(n)}
            )
            for group_values, idx in groups.items():
                if len(idx) == 0:
                    continue
                key = cm.group_key(group_values) if cm.train_groups else ()
                gkey = _group_key_str(key)
                if key not in cm.models or gkey not in cm.alpha_table:
                    logger.warning("No XGBoost count model for group %s; skipping %d rows", key, len(idx))
                    continue
                stages = cm.models[key]
                consts = cm.constants.get(gkey, {})
                gdf = test_data.iloc[idx]
                m_rows = len(gdf)
                X, _, _ = build_stacked_horizon_frame(gdf, spec, [np.arange(m_rows, dtype=np.intp)] * n_h)

                tab = cm.alpha_table[gkey]
                a_mat = np.tile(np.asarray(tab[_ALL_KEY], dtype=np.float64), (m_rows, 1))
                if cm.alpha_group_col is not None and cm.alpha_group_col in gdf.columns:
                    regs = gdf[cm.alpha_group_col].map(_regime_str).to_numpy(dtype=object)
                    for r in pd.unique(regs):
                        if str(r) in tab:
                            a_mat[regs == r] = np.asarray(tab[str(r)], dtype=np.float64)
                a_flat = a_mat.T.reshape(-1)

                if not cm.hurdle:
                    mu_flat = _predict_xgboost_stage(stages["mean"], X, s_num, s_cat)
                    mu[idx] = mu_flat.reshape(n_h, m_rows).T
                else:
                    pi_flat = (
                        _predict_xgboost_stage(stages["zero"], X, s_num, s_cat)
                        if "zero" in stages
                        else np.full(len(X), consts.get("pi", 0.0))
                    )
                    m_flat = (
                        _predict_xgboost_stage(stages["positive"], X, s_num, s_cat)
                        if "positive" in stages
                        else np.full(len(X), consts.get("pos_mean", _MIN_COND_MEAN))
                    )
                    m_flat = np.maximum(m_flat, _MIN_COND_MEAN)
                    lam_flat = zt_lambda_from_conditional_mean(m_flat, a_flat)
                    pi_flat = np.clip(pi_flat, 0.0, 1.0)
                    pi[idx] = pi_flat.reshape(n_h, m_rows).T
                    lam[idx] = lam_flat.reshape(n_h, m_rows).T
                    mu[idx] = (pi_flat * m_flat).reshape(n_h, m_rows).T
                alpha[idx] = a_mat
                del X

        schema = self.forecast_schema(target_cols=spec.target_cols, hurdle=cm.hurdle)
        new_cols: dict[str, np.ndarray] = {}
        for h_i, t in enumerate(spec.target_cols):
            if cm.hurdle:
                new_cols[schema.pi_col(t)] = pi[:, h_i]
                new_cols[schema.lambda_col(t)] = lam[:, h_i]
            new_cols[schema.mean_col(t)] = mu[:, h_i]
            new_cols[schema.alpha_col(t)] = alpha[:, h_i]
        test_data = pd.concat(
            [
                test_data.drop(columns=[c for c in new_cols if c in test_data.columns]),
                pd.DataFrame(new_cols, index=test_data.index),
            ],
            axis=1,
        )
        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(spec.target_cols))
        schema.attach(test_data)
        logger.info("XGBoost count predictions for %d rows completed in %.2fs", n, time.perf_counter() - t0)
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
        model: XGBoostCountModel | None = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """Predict and convolve exact Poisson / NB2 / hurdle per-period PMFs over the lead time via ``DDLTCalculator.from_glm_group``."""
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        cm = model if model is not None else self.model
        if cm is None:
            raise ValueError(f"{type(self).__name__} has not been fitted yet.")
        schema = self.forecast_schema(target_cols=cm.target_cols, hurdle=cm.hurdle)
        if df is not None and period is None and schema.has_predictions(df):
            predictions = df.copy()
        else:
            predictions = self.predict(ts, df=df, model=cm, period=period)
        _, target_cols, _, period_col = self._resolve_inference_inputs(
            ts=ts, df=predictions, fallback_target_cols=cm.target_cols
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
                use_hurdle=cm.hurdle,
            ),
        )

    def save(self, out_dir: Path | str, prefix: str | None = None) -> Path:
        if self.model is None:
            raise ValueError(f"{type(self).__name__} has not been fitted yet.")
        eff_prefix = self._default_prefix if prefix is None else prefix
        out_path = Path(out_dir)
        self._save_base_context(
            out_path,
            extra_meta={
                "distribution": self.distribution,
                "hurdle": self.hurdle,
                "mean_objective": self.mean_objective,
                "train_groups": self.train_groups,
                "extra_cat_cols": list(self.extra_cat_cols),
                "num_valid_periods": self.num_valid_periods,
                "num_valid_days": self.num_valid_periods,
                "max_train_periods": self.max_train_periods,
                "max_train_days": self.max_train_periods,
                "xgboost_params": self.xgboost_params,
                "zero_xgboost_params": self.zero_xgboost_params,
                "positive_xgboost_params": self.positive_xgboost_params,
                "restrict_future_leads": self.restrict_future_leads,
                "velocity_tiers": self.velocity_tiers,
                "stacked_zero_subsample_frac": self.stacked_zero_subsample_frac,
                "horizon_subsample_frac": self.horizon_subsample_frac,
                "anchor_col": self.anchor_col,
                "alpha_horizon_edges": list(self.alpha_horizon_edges),
                "alpha_group_col": self.alpha_group_col,
                "min_alpha_rows": self.min_alpha_rows,
                "prefix": eff_prefix,
            },
        )
        self.model.save(out_path, prefix=eff_prefix)
        return out_path

    @classmethod
    def load(
        cls,
        out_dir: Path | str,
        prefix: str | None = None,
        device: str | None = "auto",
    ) -> "XGBoostCountForecaster":
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        eff_prefix = meta.get("prefix", cls._default_prefix if prefix is None else prefix)
        cm = XGBoostCountModel.load(out_path, prefix=eff_prefix, device=device)

        init_kwargs: dict[str, Any] = dict(
            distribution=meta.get("distribution", cm.distribution),
            mean_objective=meta.get("mean_objective", cm.mean_objective),
            train_groups=meta.get("train_groups", cm.train_groups),
            extra_cat_cols=tuple(meta.get("extra_cat_cols", ("item_id", "dept_id", "cat_id"))),
            num_valid_periods=int(meta.get("num_valid_periods", meta.get("num_valid_days", 28))),
            max_train_periods=meta.get("max_train_periods", meta.get("max_train_days")),
            xgboost_params=meta.get("xgboost_params"),
            zero_xgboost_params=meta.get("zero_xgboost_params"),
            positive_xgboost_params=meta.get("positive_xgboost_params"),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            velocity_tiers=meta.get("velocity_tiers", False),
            stacked_zero_subsample_frac=float(meta.get("stacked_zero_subsample_frac", 0.25)),
            horizon_subsample_frac=float(meta.get("horizon_subsample_frac", 1.0)),
            anchor_col=meta.get("anchor_col", "auto"),
            alpha_horizon_edges=tuple(meta.get("alpha_horizon_edges", (0, 1, 4, 8))),
            alpha_group_col=meta.get("alpha_group_col", cm.alpha_group_col),
            min_alpha_rows=int(meta.get("min_alpha_rows", 200)),
        )
        if cls is XGBoostHurdleForecaster:
            forecaster: XGBoostCountForecaster = cls(**init_kwargs)
        else:
            forecaster = cls(hurdle=bool(meta.get("hurdle", cm.hurdle)), **init_kwargs)

        forecaster.model = cm
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(cm.target_cols)
            forecaster.feature_cols_ = list(cm.feature_cols)
            forecaster.cat_feature_cols_ = list(cm.cat_feature_cols)
        return forecaster

@register_forecaster("xgboost_hurdle")
class XGBoostHurdleForecaster(XGBoostCountForecaster):
    """
    Two-stage Zero-Hurdle Parametric Count XGBoost Forecaster (convenience subclass of
    :class:`XGBoostCountForecaster` with ``hurdle=True`` fixed).

    - ``distribution="nbinom"`` (default): combines two-stage Hurdle XGBoost (``binary:logistic``
      occurrence + positive ``count:poisson`` / ``reg:tweedie`` magnitude) with a Zero-Truncated
      Negative Binomial (ZTNB2) count head calibrated on held-out positive validation rows.
    - ``distribution="poisson"``: two-stage Hurdle XGBoost with a Zero-Truncated Poisson (ZTP) head.
    """

    forecaster_type = "xgboost_hurdle"
    _default_prefix = "xgboost_hurdle"

    def __init__(
        self,
        distribution: str = "nbinom",
        mean_objective: str = "count:poisson",
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        xgboost_params: dict[str, Any] | None = None,
        zero_xgboost_params: dict[str, Any] | None = None,
        positive_xgboost_params: dict[str, Any] | None = None,
        restrict_future_leads: bool = False,
        velocity_tiers: bool | str = False,
        stacked_zero_subsample_frac: float = 0.25,
        horizon_subsample_frac: float = 1.0,
        anchor_col: str | None = "auto",
        alpha_horizon_edges: tuple[int, ...] = (0, 1, 4, 8),
        alpha_group_col: str | None = "demand_regime",
        min_alpha_rows: int = 200,
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ):
        super().__init__(
            distribution=distribution,
            hurdle=True,
            mean_objective=mean_objective,
            train_groups=train_groups,
            extra_cat_cols=extra_cat_cols,
            num_valid_periods=num_valid_periods,
            max_train_periods=max_train_periods,
            xgboost_params=xgboost_params,
            zero_xgboost_params=zero_xgboost_params,
            positive_xgboost_params=positive_xgboost_params,
            restrict_future_leads=restrict_future_leads,
            velocity_tiers=velocity_tiers,
            stacked_zero_subsample_frac=stacked_zero_subsample_frac,
            horizon_subsample_frac=horizon_subsample_frac,
            anchor_col=anchor_col,
            alpha_horizon_edges=alpha_horizon_edges,
            alpha_group_col=alpha_group_col,
            min_alpha_rows=min_alpha_rows,
            num_valid_days=num_valid_days,
            max_train_days=max_train_days,
        )
