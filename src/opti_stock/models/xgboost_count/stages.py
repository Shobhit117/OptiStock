"""Stage-specific two-regime base_margin calibration, XGBoostStageBundle, and stage fit/predict."""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import logging
from typing import Any

import numpy as np
import pandas as pd

from opti_stock.models.catboost_count import _MIN_COND_MEAN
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

logger = logging.getLogger(__name__)


SUPPORTED_COUNT_MEAN_OBJECTIVES: tuple[str, ...] = (
    "count:poisson",
    "reg:tweedie",
)

DEFAULT_XGBOOST_COUNT_PARAMS: dict[str, Any] = {
    **DEFAULT_XGBOOST_MEAN_PARAMS,
}

_PROB_EPS = 1e-5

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
