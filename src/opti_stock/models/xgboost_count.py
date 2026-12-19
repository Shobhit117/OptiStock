r"""
Parametric count and zero-hurdle XGBoost forecasters on CPU & CUDA (`models/xgboost_count.py`).

What this module provides
-------------------------
Unifies three parametric gradient-boosted count architectures behind one global multi-horizon
panel pipeline (:class:`~opti_stock.models.catboost_quantile.HorizonStackSpec` + GPU/CPU
``QuantileDMatrix``) that emits exact discrete predictive distributions:

1. **(i) Single-Stage Count XGBoost** (``XGBoostCountForecaster(hurdle=False, distribution=...)``):
   - Conditional mean stage ``mu(x, h) = E[Y | x, h]`` trained with Poisson deviance
     (``mean_objective="count:poisson"``, default) or Tweedie deviance (``mean_objective="reg:tweedie"``)
     and two-regime multiplicative log-link ``base_margin`` anchoring.
   - ``distribution="poisson"``: ``Y ~ Poisson(mu(x, h))`` (``alpha = 0``).
   - ``distribution="nbinom"``: ``Y ~ NB2(mu(x, h), alpha)`` where ``alpha`` is estimated by
     weighted 1-D maximum likelihood on the temporally held-out validation window per
     ``(alpha_group_col, alpha_horizon_edges)`` bucket with hierarchical fallback.

2. **(ii) Two-Stage Hurdle XGBoost** (``hurdle=True, distribution="poisson"``):
   - Stage 1 (``"zero"``): ``binary:logistic`` classifier on all rows predicting positive
     demand probability ``pi(x, h) = P(Y > 0 | x, h)``, initialized with a Poisson-consistent
     two-regime log-odds ``base_margin`` (``pi_0(b) = 1 - exp(-r_+ * b)`` on active baselines
     and ``pi_zero`` on zero baselines).
   - Stage 2 (``"positive"``): ``count:poisson`` (or ``reg:tweedie``) regressor trained strictly
     on positive observations ``Y >= 1`` predicting ``m(x, h) = E[Y | Y > 0, x, h]``, initialized
     with the matching zero-truncated Poisson conditional mean ``base_margin``
     (``m_0(b) = (s_+ * b) / (1 - exp(-s_+ * b)) >= 1``).
   - Combined with a Zero-Truncated Poisson (``ZTP(lambda)``) count distribution by inverting
     ``lambda / (1 - exp(-lambda)) = m(x, h)``.

3. **(iii) Combined Hurdle + Negative Binomial Count XGBoost**
   (``XGBoostCountForecaster(distribution="nbinom", hurdle=True)`` or :class:`XGBoostHurdleForecaster`):
   - Pairs the two-stage Hurdle XGBoost occurrence + positive-magnitude models from (ii) with a
     **Zero-Truncated Negative Binomial (ZTNB2)** positive count head whose overdispersion ``alpha``
     is fitted by weighted MLE strictly on held-out positive validation observations ``Y_val >= 1``
     and inverted via ``lambda / (1 - (1 + alpha * lambda)**(-1 / alpha)) = m(x, h)``.
   - Separating zero-inflation (absorbed by ``pi(x, h)``) from positive basket-size dispersion
     (captured by ZTNB2 ``alpha``) prevents excess zeros from artificially inflating upper tails
     while capturing multi-unit basket spikes that ZTP under-disperses.

Output contract & downstream integration
----------------------------------------
Predictions follow the canonical parametric schema (``<target>_mu``, ``<target>_alpha``, plus
``<target>_pi`` and ``<target>_lambda`` when ``hurdle=True``), reusing the exact log-space Numba
Poisson / NB2 / zero-hurdle kernels in :meth:`DDLTCalculator.from_glm_group`,
:func:`populate_model_quantiles`, :func:`evaluate_forecast_pit`, :func:`evaluate_ddlt_calibration`,
:class:`RegimeRouterForecaster`, and :class:`PackedDDLTBundle` without modification.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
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
from opti_stock.models.xgboost_mean import (
    DEFAULT_XGBOOST_MEAN_PARAMS,
    _compute_mean_base_margin,
    _extract_raw_baseline,
    _fit_mean_margin_calibration,
)
from opti_stock.models.xgboost_quantile import (
    _select_anchor_column,
    prepare_xgboost_features,
    resolve_xgboost_device,
)

if TYPE_CHECKING:
    from opti_stock.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)

SUPPORTED_COUNT_MEAN_OBJECTIVES: tuple[str, ...] = (
    "count:poisson",
    "reg:tweedie",
)

DEFAULT_XGBOOST_COUNT_PARAMS: dict[str, Any] = {
    **DEFAULT_XGBOOST_MEAN_PARAMS,
}

_PROB_EPS = 1e-5


# ---------------------------------------------------------------------------
# Stage-specific two-regime base_margin calibration (binary logit & ZT positive)
# ---------------------------------------------------------------------------


def _ztp_cond_mean(x: np.ndarray) -> np.ndarray:
    """Overflow-safe ``x / (1 - exp(-x))`` on ``x >= 0`` (limit ``1 + 0.5 * x`` as ``x -> 0+``)."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    small = x < 1e-4
    large = x > 40.0
    safe_x = np.where(small | large, 1.0, x)
    mid = safe_x / np.maximum(-np.expm1(-safe_x), 1e-300)
    return np.where(small, 1.0 + 0.5 * x, np.where(large, x, mid))


def _fit_binary_margin_calibration(
    X_df: pd.DataFrame,
    y_bin: np.ndarray,
    w_train: np.ndarray | None,
    anchor_col: str | None,
    anchor_is_log1p: bool,
) -> tuple[float, float]:
    """
    Calibrate two-regime baseline occurrence parameters ``(pi_zero, rate_pos)`` so that
    ``P_0(Y > 0 | b <= 0) = pi_zero`` and ``P_0(Y > 0 | b > 0) = 1 - exp(-rate_pos * b)``
    match empirical weighted occurrence rates at Tree 0.
    """
    yb = np.clip(np.asarray(y_bin, dtype=np.float64), 0.0, 1.0)
    w64 = (
        np.maximum(np.asarray(w_train, dtype=np.float64), 0.0)
        if w_train is not None
        else np.ones(len(yb), dtype=np.float64)
    )
    tot_w = float(np.sum(w64))
    global_pi = float(np.clip(np.dot(w64, yb) / tot_w if tot_w > 0.0 else 0.5, _PROB_EPS, 1.0 - _PROB_EPS))

    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None:
        return global_pi, 0.0

    zero_mask = b_vec <= 1e-6
    pos_mask = ~zero_mask

    if np.any(zero_mask):
        wz = w64[zero_mask]
        wz_sum = float(np.sum(wz))
        pi_zero = float(
            np.clip(np.dot(wz, yb[zero_mask]) / wz_sum if wz_sum > 0.0 else global_pi, _PROB_EPS, 1.0 - _PROB_EPS)
        )
    else:
        pi_zero = global_pi

    if np.any(pos_mask):
        wp = w64[pos_mask]
        wp_sum = float(np.sum(wp))
        bp = b_vec[pos_mask]
        target_pi = float(
            np.clip(np.dot(wp, yb[pos_mask]) / wp_sum if wp_sum > 0.0 else global_pi, _PROB_EPS, 1.0 - _PROB_EPS)
        )
        lo, hi = -20.0, 20.0
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            r = float(np.exp(mid))
            pred_p = -np.expm1(-np.clip(r * bp, 0.0, 60.0))
            avg_p = float(np.dot(wp, pred_p) / wp_sum) if wp_sum > 0.0 else target_pi
            if avg_p < target_pi:
                lo = mid
            else:
                hi = mid
        rate_pos = float(np.exp(0.5 * (lo + hi)))
    else:
        rate_pos = 1.0

    return pi_zero, rate_pos


def _compute_binary_base_margin(
    X_df: pd.DataFrame,
    anchor_col: str | None,
    anchor_is_log1p: bool,
    pi_zero: float | None,
    rate_pos: float | None,
) -> np.ndarray | None:
    """Evaluate 1D ``float32`` log-odds ``base_margin`` for Stage 1 ``binary:logistic``."""
    if pi_zero is None or rate_pos is None:
        return None
    n_rows = len(X_df)
    pz = float(np.clip(pi_zero, _PROB_EPS, 1.0 - _PROB_EPS))
    rp = max(float(rate_pos), 0.0)
    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None or rp <= 0.0:
        p0 = np.full(n_rows, pz, dtype=np.float64)
    else:
        p_active = -np.expm1(-np.clip(rp * b_vec, 0.0, 60.0))
        p0 = np.where(b_vec <= 1e-6, pz, p_active)
    p0 = np.clip(p0, _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(p0 / (1.0 - p0)).astype(np.float32, copy=False)


def _fit_positive_margin_calibration(
    X_df: pd.DataFrame,
    y_pos: np.ndarray,
    w_train: np.ndarray | None,
    anchor_col: str | None,
    anchor_is_log1p: bool,
) -> tuple[float, float]:
    """
    Calibrate positive-stage baseline parameters ``(pos_mean_zero, scale_pos)`` on ``y_pos >= 1``
    so ``E_0[Y | Y > 0, b <= 0] = pos_mean_zero >= 1`` and
    ``E_0[Y | Y > 0, b > 0] = (scale_pos * b) / (1 - exp(-scale_pos * b)) >= 1`` match the
    weighted conditional positive mean at Tree 0.
    """
    yp = np.maximum(np.asarray(y_pos, dtype=np.float64), 1.0)
    w64 = (
        np.maximum(np.asarray(w_train, dtype=np.float64), 0.0)
        if w_train is not None
        else np.ones(len(yp), dtype=np.float64)
    )
    tot_w = float(np.sum(w64))
    global_pos_mean = max(float(np.dot(w64, yp) / tot_w) if tot_w > 0.0 else 1.1, _MIN_COND_MEAN)

    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None:
        return global_pos_mean, 0.0

    zero_mask = b_vec <= 1e-6
    pos_mask = ~zero_mask

    if np.any(zero_mask):
        wz = w64[zero_mask]
        wz_sum = float(np.sum(wz))
        pos_mean_zero = max(
            float(np.dot(wz, yp[zero_mask]) / wz_sum) if wz_sum > 0.0 else global_pos_mean,
            _MIN_COND_MEAN,
        )
    else:
        pos_mean_zero = global_pos_mean

    if np.any(pos_mask):
        wp = w64[pos_mask]
        wp_sum = float(np.sum(wp))
        bp = b_vec[pos_mask]
        target_m = max(float(np.dot(wp, yp[pos_mask]) / wp_sum) if wp_sum > 0.0 else global_pos_mean, 1.0)
        if target_m <= 1.0 + 1e-5:
            scale_pos = 1e-6
        else:
            lo, hi = -20.0, 20.0
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                s = float(np.exp(mid))
                pred_m = _ztp_cond_mean(s * bp)
                avg_m = float(np.dot(wp, pred_m) / wp_sum) if wp_sum > 0.0 else target_m
                if avg_m < target_m:
                    lo = mid
                else:
                    hi = mid
            scale_pos = float(np.exp(0.5 * (lo + hi)))
    else:
        scale_pos = 1.0

    return pos_mean_zero, scale_pos


def _compute_positive_base_margin(
    X_df: pd.DataFrame,
    anchor_col: str | None,
    anchor_is_log1p: bool,
    pos_mean_zero: float | None,
    scale_pos: float | None,
) -> np.ndarray | None:
    """Evaluate 1D ``float32`` log-scale ``base_margin`` for Stage 2 ``Y | Y > 0``."""
    if pos_mean_zero is None or scale_pos is None:
        return None
    n_rows = len(X_df)
    mz = max(float(pos_mean_zero), _MIN_COND_MEAN)
    sp = max(float(scale_pos), 0.0)
    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None or sp <= 0.0:
        pred0 = np.full(n_rows, mz, dtype=np.float64)
    else:
        pred0 = np.where(b_vec <= 1e-6, mz, np.maximum(_ztp_cond_mean(sp * b_vec), _MIN_COND_MEAN))
    return np.log(pred0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Low-level XGBoost stage training & inference (CPU + CUDA)
# ---------------------------------------------------------------------------


def _normalize_xgboost_stage_params(
    params: dict[str, Any] | None,
    objective: str,
    has_eval: bool,
) -> tuple[dict[str, Any], int, int | None, bool | int]:
    merged = {**DEFAULT_XGBOOST_COUNT_PARAMS, **(params or {})}

    if "num_boost_round" in merged:
        num_boost_round = int(merged.pop("num_boost_round"))
        merged.pop("n_estimators", None)
        merged.pop("iterations", None)
    elif "iterations" in merged:
        num_boost_round = int(merged.pop("iterations"))
        merged.pop("n_estimators", None)
    else:
        num_boost_round = int(merged.pop("n_estimators", 600))

    if "depth" in merged and (params is not None and "depth" in params and "max_depth" not in params):
        merged["max_depth"] = int(merged.pop("depth"))
    else:
        merged.pop("depth", None)

    if "l2_leaf_reg" in merged and (params is not None and "l2_leaf_reg" in params and "reg_lambda" not in params):
        merged["reg_lambda"] = float(merged.pop("l2_leaf_reg"))
    else:
        merged.pop("l2_leaf_reg", None)

    if "random_seed" in merged and (params is not None and "random_seed" in params and "seed" not in params):
        merged["seed"] = int(merged.pop("random_seed"))
    else:
        merged.pop("random_seed", None)

    for thread_alias in ("thread_count", "n_jobs"):
        if thread_alias in merged:
            val = merged.pop(thread_alias)
            if params is not None and thread_alias in params and "nthread" not in params:
                merged["nthread"] = int(val)

    if "task_type" in merged:
        tt = str(merged.pop("task_type")).strip().lower()
        if params is not None and "task_type" in params and "device" not in params:
            merged["device"] = "cuda" if tt == "gpu" else ("cpu" if tt == "cpu" else "auto")

    early_stopping_rounds = merged.pop("early_stopping_rounds", 50)
    if not has_eval or early_stopping_rounds is None or int(early_stopping_rounds) <= 0:
        early_stopping_rounds = None
    else:
        early_stopping_rounds = int(early_stopping_rounds)

    if "verbose" in merged:
        v_raw = merged.pop("verbose")
        if params is not None and "verbose" in params and "verbose_eval" not in params:
            merged["verbose_eval"] = v_raw
    verbose_eval = merged.pop("verbose_eval", False)

    merged.pop("eval_metric", None)
    merged["device"] = resolve_xgboost_device(merged.get("device", "auto"))
    merged["tree_method"] = str(merged.get("tree_method", "hist"))
    merged["objective"] = objective
    if objective == "reg:tweedie":
        merged.setdefault("tweedie_variance_power", 1.3)
    else:
        merged.pop("tweedie_variance_power", None)
    if objective == "binary:logistic":
        merged["eval_metric"] = "logloss"
    merged.setdefault("verbosity", 0)

    return merged, num_boost_round, early_stopping_rounds, verbose_eval


@dataclass
class XGBoostStageBundle:
    """Fitted ``xgboost.Booster`` for one count/hurdle stage (``"mean"``, ``"zero"``, or ``"positive"``)."""

    booster: Any
    stage: str
    feature_names: list[str]
    cat_categories: dict[str, list[str]] = field(default_factory=dict)
    best_iteration: int = 0
    best_score: float | None = None
    device: str = "cpu"
    objective: str = "count:poisson"
    anchor_col: str | None = None
    anchor_is_log1p: bool = True
    margin_zero: float | None = None
    margin_scale: float | None = None

    @property
    def feature_names_(self) -> list[str]:
        return list(self.feature_names)

    def get_best_iteration(self) -> int:
        return int(self.best_iteration)

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        scores = self.booster.get_score(importance_type=importance_type)
        out = np.zeros(len(self.feature_names), dtype=float)
        for idx, name in enumerate(self.feature_names):
            if name in scores:
                val = scores[name]
                out[idx] = float(np.mean(val)) if isinstance(val, (list, tuple, np.ndarray)) else float(val)
            elif f"f{idx}" in scores:
                val = scores[f"f{idx}"]
                out[idx] = float(np.mean(val)) if isinstance(val, (list, tuple, np.ndarray)) else float(val)
        return out


def _compute_stage_base_margin(
    stage: str,
    objective: str,
    X_df: pd.DataFrame,
    anchor_col: str | None,
    anchor_is_log1p: bool,
    margin_zero: float | None,
    margin_scale: float | None,
) -> np.ndarray | None:
    if stage == "zero":
        return _compute_binary_base_margin(
            X_df,
            anchor_col=anchor_col,
            anchor_is_log1p=anchor_is_log1p,
            pi_zero=margin_zero,
            rate_pos=margin_scale,
        )
    if stage == "positive":
        return _compute_positive_base_margin(
            X_df,
            anchor_col=anchor_col,
            anchor_is_log1p=anchor_is_log1p,
            pos_mean_zero=margin_zero,
            scale_pos=margin_scale,
        )
    return _compute_mean_base_margin(
        X_df,
        anchor_col=anchor_col,
        anchor_is_log1p=anchor_is_log1p,
        mean_zero=margin_zero,
        scale_pos=margin_scale,
        objective=objective,
    )


def _fit_xgboost_stage(
    stage: str,
    objective: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_va: pd.DataFrame | None,
    y_va: np.ndarray | None,
    w_va: np.ndarray | None,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None,
    anchor_col: str | None = "auto",
    anchor_is_log1p: bool = True,
) -> XGBoostStageBundle:
    """Fit one stacked XGBoost stage (``"mean"``, ``"zero"``, or ``"positive"``) on CPU or CUDA."""
    import xgboost as xgb

    has_eval = X_va is not None and y_va is not None and len(X_va) > 0
    if has_eval and stage == "zero" and y_va is not None and len(np.unique(y_va)) < 2:
        has_eval = False

    booster_params, num_boost_round, early_stopping_rounds, verbose_eval = _normalize_xgboost_stage_params(
        params, objective=objective, has_eval=has_eval
    )

    X_tr_prep, cat_categories = prepare_xgboost_features(X_tr, num_cols, cat_cols)
    if stage == "zero":
        y_tr_f32 = np.clip(np.asarray(y_tr, dtype=np.float32), 0.0, 1.0)
    else:
        y_tr_f32 = np.maximum(np.asarray(y_tr, dtype=np.float32), 0.0)
    w_tr_f32 = np.asarray(w_tr, dtype=np.float32) if w_tr is not None else None

    resolved_anchor = _select_anchor_column(num_cols, anchor_col=anchor_col)
    use_margin = anchor_col is not None and str(anchor_col).strip().lower() != "none"
    margin_zero: float | None = None
    margin_scale: float | None = None
    bm_tr: np.ndarray | None = None
    if use_margin:
        if stage == "zero":
            margin_zero, margin_scale = _fit_binary_margin_calibration(
                X_tr_prep, y_tr_f32, w_tr_f32, anchor_col=resolved_anchor, anchor_is_log1p=anchor_is_log1p
            )
        elif stage == "positive":
            margin_zero, margin_scale = _fit_positive_margin_calibration(
                X_tr_prep, y_tr_f32, w_tr_f32, anchor_col=resolved_anchor, anchor_is_log1p=anchor_is_log1p
            )
        else:
            margin_zero, margin_scale = _fit_mean_margin_calibration(
                X_tr_prep, y_tr_f32, w_tr_f32, anchor_col=resolved_anchor, anchor_is_log1p=anchor_is_log1p
            )
        bm_tr = _compute_stage_base_margin(
            stage,
            objective,
            X_tr_prep,
            anchor_col=resolved_anchor,
            anchor_is_log1p=anchor_is_log1p,
            margin_zero=margin_zero,
            margin_scale=margin_scale,
        )

    dtrain = xgb.QuantileDMatrix(
        X_tr_prep,
        y_tr_f32,
        weight=w_tr_f32,
        base_margin=bm_tr,
        max_bin=int(booster_params.get("max_bin", 256)),
        enable_categorical=True,
    )
    del X_tr_prep, bm_tr

    evals: list[tuple[Any, str]] = []
    deval = None
    if has_eval and X_va is not None and y_va is not None:
        X_ev_prep, _ = prepare_xgboost_features(X_va, num_cols, cat_cols, cat_categories=cat_categories)
        if stage == "zero":
            y_ev_f32 = np.clip(np.asarray(y_va, dtype=np.float32), 0.0, 1.0)
        else:
            y_ev_f32 = np.maximum(np.asarray(y_va, dtype=np.float32), 0.0)
        w_ev_f32 = np.asarray(w_va, dtype=np.float32) if w_va is not None else None
        bm_ev = (
            _compute_stage_base_margin(
                stage,
                objective,
                X_ev_prep,
                anchor_col=resolved_anchor,
                anchor_is_log1p=anchor_is_log1p,
                margin_zero=margin_zero,
                margin_scale=margin_scale,
            )
            if use_margin
            else None
        )
        deval = xgb.QuantileDMatrix(
            X_ev_prep,
            y_ev_f32,
            weight=w_ev_f32,
            base_margin=bm_ev,
            ref=dtrain,
            max_bin=int(booster_params.get("max_bin", 256)),
            enable_categorical=True,
        )
        del X_ev_prep, bm_ev
        evals = [(deval, "val")]

    booster = xgb.train(
        booster_params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=evals,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=verbose_eval if evals else False,
    )

    best_it = int(getattr(booster, "best_iteration", booster.num_boosted_rounds() - 1))
    best_score_raw = getattr(booster, "best_score", None)
    best_score = float(best_score_raw) if best_score_raw is not None and np.isfinite(best_score_raw) else None

    total_rounds = int(booster.num_boosted_rounds())
    if 0 <= best_it < total_rounds - 1:
        booster = booster[: best_it + 1]

    del dtrain, deval, evals
    gc.collect()

    return XGBoostStageBundle(
        booster=booster,
        stage=stage,
        feature_names=list(num_cols) + list(cat_cols),
        cat_categories=cat_categories,
        best_iteration=best_it,
        best_score=best_score,
        device=str(booster_params.get("device", "cpu")),
        objective=objective,
        anchor_col=resolved_anchor,
        anchor_is_log1p=anchor_is_log1p,
        margin_zero=margin_zero,
        margin_scale=margin_scale,
    )


def _predict_xgboost_stage(
    bundle: XGBoostStageBundle,
    X: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    batch_size: int = 500_000,
) -> np.ndarray:
    """Predict probabilities (``stage="zero"``) or non-negative means in VRAM-bounded batches."""
    import xgboost as xgb

    n_rows = len(X)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)

    def _chunk(sub_df: pd.DataFrame) -> np.ndarray:
        X_prep, _ = prepare_xgboost_features(sub_df, num_cols, cat_cols, cat_categories=bundle.cat_categories)
        bm = _compute_stage_base_margin(
            bundle.stage,
            bundle.objective,
            X_prep,
            anchor_col=bundle.anchor_col,
            anchor_is_log1p=bundle.anchor_is_log1p,
            margin_zero=bundle.margin_zero,
            margin_scale=bundle.margin_scale,
        )
        dm = xgb.DMatrix(X_prep, base_margin=bm, enable_categorical=True)
        raw = np.asarray(bundle.booster.predict(dm), dtype=np.float64).ravel()
        del dm, bm, X_prep
        if bundle.stage == "zero":
            return np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return np.maximum(0.0, np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0))

    if n_rows <= batch_size:
        return _chunk(X)
    return np.concatenate(
        [_chunk(X.iloc[start : min(start + batch_size, n_rows)]) for start in range(0, n_rows, batch_size)]
    )


# ---------------------------------------------------------------------------
# Serializable model container
# ---------------------------------------------------------------------------


@dataclass
class XGBoostCountModel:
    """
    Fitted container for :class:`XGBoostCountForecaster` and :class:`XGBoostHurdleForecaster`.

    ``models[group_key]`` holds ``{"mean": XGBoostStageBundle}`` (standard count) or
    ``{"zero": XGBoostStageBundle, "positive": XGBoostStageBundle}`` (zero-hurdle).
    ``alpha_table[group_key_str][regime_str]`` holds per-horizon NB2 / ZTNB2 dispersions
    (``0.0`` = Poisson), with ``"__all__"`` storing the regime-pooled fallback.
    """

    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    stack_spec: HorizonStackSpec
    distribution: str = "nbinom"
    hurdle: bool = False
    mean_objective: str = "count:poisson"
    train_groups: list[str] = field(default_factory=list)
    alpha_group_col: str | None = "demand_regime"
    models: dict[tuple, dict[str, XGBoostStageBundle]] = field(default_factory=dict)
    alpha_table: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    constants: dict[str, dict[str, float]] = field(default_factory=dict)

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Tidy feature importances for every fitted stage (``"mean"``, ``"zero"``, ``"positive"``)."""
        rows = []
        for key, stages in self.models.items():
            for stage, bundle in stages.items():
                for feat, imp in zip(bundle.feature_names_, bundle.get_feature_importance(importance_type)):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, key)),
                            "stage": stage,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "xgboost_count") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "stack_spec": self.stack_spec.to_dict(),
            "distribution": self.distribution,
            "hurdle": self.hurdle,
            "mean_objective": self.mean_objective,
            "train_groups": self.train_groups,
            "alpha_group_col": self.alpha_group_col,
            "alpha_table": self.alpha_table,
            "constants": self.constants,
            "models": [],
        }
        for key, stages in self.models.items():
            gstr = "_".join(str(k) for k in key) or "all"
            for stage, bundle in stages.items():
                fname = f"{prefix}_{gstr}_{stage}.ubj"
                bundle.booster.save_model(str(out_dir / fname))
                meta["models"].append(
                    {
                        "group_key": [str(k) for k in key],
                        "stage": stage,
                        "file": fname,
                        "feature_names": list(bundle.feature_names),
                        "cat_categories": bundle.cat_categories,
                        "best_iteration": bundle.get_best_iteration(),
                        "best_score": bundle.best_score,
                        "device": bundle.device,
                        "objective": bundle.objective,
                        "anchor_col": bundle.anchor_col,
                        "anchor_is_log1p": bundle.anchor_is_log1p,
                        "margin_zero": bundle.margin_zero,
                        "margin_scale": bundle.margin_scale,
                    }
                )
        (out_dir / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        out_dir: Path | str,
        prefix: str = "xgboost_count",
        device: str | None = "auto",
    ) -> "XGBoostCountModel":
        import xgboost as xgb

        out_dir = Path(out_dir)
        meta_path = out_dir / f"{prefix}_meta.json"
        if not meta_path.exists():
            alt = "xgboost_hurdle" if prefix == "xgboost_count" else "xgboost_count"
            if (out_dir / f"{alt}_meta.json").exists():
                meta_path = out_dir / f"{alt}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stack_spec = HorizonStackSpec.from_dict(meta["stack_spec"])
        obj = cls(
            target_cols=list(meta["target_cols"]),
            feature_cols=list(meta["feature_cols"]),
            cat_feature_cols=list(meta["cat_feature_cols"]),
            stack_spec=stack_spec,
            distribution=str(meta["distribution"]),
            hurdle=bool(meta["hurdle"]),
            mean_objective=str(meta.get("mean_objective", "count:poisson")),
            train_groups=list(meta["train_groups"]),
            alpha_group_col=meta.get("alpha_group_col"),
            alpha_table={
                g: {r: [float(a) for a in v] for r, v in d.items()} for g, d in meta["alpha_table"].items()
            },
            constants={g: {k: float(v) for k, v in d.items()} for g, d in meta.get("constants", {}).items()},
        )
        resolved_dev = resolve_xgboost_device(device)
        default_fnames = stack_spec.stacked_num_cols + stack_spec.stacked_cat_cols
        for entry in meta["models"]:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / entry["file"]))
            bst.set_param({"device": resolved_dev})
            stage = str(entry["stage"])
            default_obj = "binary:logistic" if stage == "zero" else obj.mean_objective
            bundle = XGBoostStageBundle(
                booster=bst,
                stage=stage,
                feature_names=list(entry.get("feature_names", default_fnames)),
                cat_categories={str(k): list(v) for k, v in entry.get("cat_categories", {}).items()},
                best_iteration=int(entry.get("best_iteration", max(0, bst.num_boosted_rounds() - 1))),
                best_score=entry.get("best_score"),
                device=resolved_dev,
                objective=str(entry.get("objective", default_obj)),
                anchor_col=entry.get("anchor_col"),
                anchor_is_log1p=bool(entry.get("anchor_is_log1p", True)),
                margin_zero=entry.get("margin_zero"),
                margin_scale=entry.get("margin_scale"),
            )
            obj.models.setdefault(tuple(entry["group_key"]), {})[stage] = bundle
        return obj


# ---------------------------------------------------------------------------
# Forecasters: XGBoostCountForecaster & XGBoostHurdleForecaster
# ---------------------------------------------------------------------------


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
