r"""
XGBoost multi-quantile regression for GPU-accelerated single-model multi-horizon demand forecasting.

What this module does
---------------------
Provides GPU-native joint multi-quantile training and inference (:func:`train_xgboost_quantile_stacked`,
:func:`train_xgboost_quantile`, :func:`predict_xgboost_quantile`), Universal Binary JSON (``.ubj``) +
metadata persistence (:class:`XGBoostQuantileModel`), and the high-level forecaster
(:class:`XGBoostQuantileForecaster`) sharing the exact same stacked multi-horizon panel architecture
(:class:`~probabilistic_modeling.models.catboost_quantile.HorizonStackSpec`) as
:class:`~probabilistic_modeling.models.forecasters.CatBoostQuantileForecaster`.

Why XGBoost Multi-Quantile on GPU + ``log1p`` Equivariance & ``base_margin`` Anchoring
--------------------------------------------------------------------------------------
1. **True GPU Multi-Quantile Vector Trees (``multi_strategy="multi_output_tree"``)**:
   CatBoost's CUDA backend does not support ``loss_function="MultiQuantile"`` on GPU, forcing a
   GPU fallback to train ``K`` independent single-quantile ensembles whose separate tree splits can
   produce quantile crossovers and require ``K`` boosting passes. By contrast, XGBoost 2.0+/3.x
   supports ``objective="reg:quantileerror"`` with a vector ``quantile_alpha`` and
   ``multi_strategy="multi_output_tree"`` natively on CUDA (``tree_method="hist", device="cuda"``):
   a **single** tree is grown at each boosting round with vector leaves of length ``K``, so all
   quantiles share the exact same split topology, early-stopping iteration, and ``QuantileDMatrix``
   histograms.
2. **Exact Monotone Quantile Equivariance (``target_transform="log1p"``) & Two-Regime ``base_margin``**:
   Because $g(y) = \log(1 + y)$ is strictly increasing on $[0, \infty)$, quantiles are **100%
   equivariant** with zero Jensen transformation bias:
   $$Q_\tau(\log(1 + Y) \mid X) = \log(1 + Q_\tau(Y \mid X)) \implies Q_\tau(Y \mid X) = \operatorname{expm1}(\max(0, \hat{z}_\tau(X))).$$
   Moreover, on heterogeneous retail panels spanning 4 orders of magnitude in SKU velocity, XGBoost
   3.x's global scalar ``base_score`` + smoothed Newton leaf steps would otherwise strand extreme
   quantiles ($\tau = 0.99$, where $1 - \tau = 0.01$) near the pooled assortment 99th percentile on
   zero-demand SKUs. Anchoring each row's initial ``base_margin`` on the log scale to its trailing
   baseline $m_i$ (e.g. ``rolling_mean_28``) plus learned zero-regime ($m_i \le 0$) and active-regime
   ($m_i > 0$) empirical log-residual quantiles puts every SKU at the right order of magnitude at
   tree 0, halving required boosting rounds while achieving sharp upper-tail calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd

from probabilistic_modeling.ddlt import DDLTCalculator
from probabilistic_modeling.distributions.discrete import DiscreteDistribution
from probabilistic_modeling.distributions.quantile import (
    DEFAULT_QUANTILES,
    quantiles_to_mean,
    rearrange_quantiles,
    validate_quantile_levels,
)
from probabilistic_modeling.models.base import (
    ProbabilisticForecaster,
    _apply_ddlt_across_groups,
    register_forecaster,
)
from probabilistic_modeling.models.catboost_quantile import (
    GLOBAL_MODEL_KEY,
    HorizonStackSpec,
    build_stacked_horizon_frame,
    stacked_fit_valid_indices,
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

# Default hyperparameters for XGBoost multi-quantile regression (`reg:quantileerror`).
DEFAULT_XGBOOST_PARAMS: dict[str, Any] = {
    "n_estimators": 1000,
    "learning_rate": 0.08,
    "max_depth": 8,
    "reg_lambda": 3.0,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "max_bin": 256,
    "max_cat_to_onehot": 16,
    "multi_strategy": "multi_output_tree",
    "tree_method": "hist",
    "device": "auto",
    "early_stopping_rounds": 50,
    "seed": 42,
    "nthread": -1,
    "verbose_eval": 100,
}

_CUDA_AVAILABLE_CACHE: bool | None = None
_ROLLING_MEAN_RE = re.compile(r"^rolling_mean_(\d+)$")


def is_xgboost_cuda_available() -> bool:
    """
    Return ``True`` if ``xgboost`` is built with CUDA support and can execute on a local CUDA GPU.
    Result is cached for the lifetime of the Python process.
    """
    global _CUDA_AVAILABLE_CACHE
    if _CUDA_AVAILABLE_CACHE is not None:
        return _CUDA_AVAILABLE_CACHE

    try:
        import xgboost as xgb

        if not bool(xgb.build_info().get("USE_CUDA", False)):
            _CUDA_AVAILABLE_CACHE = False
            return False
        probe_dm = xgb.QuantileDMatrix(
            np.array([[0.0], [1.0]], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        )
        xgb.train(
            {"objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_depth": 1},
            probe_dm,
            num_boost_round=1,
            verbose_eval=False,
        )
        _CUDA_AVAILABLE_CACHE = True
    except Exception:
        _CUDA_AVAILABLE_CACHE = False
    return _CUDA_AVAILABLE_CACHE


def resolve_xgboost_device(device: str | None = "auto") -> str:
    """
    Normalize a requested device specifier (``"auto"``, ``"cuda"``, ``"gpu"``, ``"cuda:0"``, ``"cpu"``)
    into a valid XGBoost 2.0+/3.x ``device`` parameter string.
    """
    if device is None:
        return "cuda" if is_xgboost_cuda_available() else "cpu"
    norm = str(device).strip().lower()
    if norm in ("", "auto"):
        return "cuda" if is_xgboost_cuda_available() else "cpu"
    if norm == "gpu":
        return "cuda"
    return norm


def _weighted_empirical_quantiles(
    values: np.ndarray,
    weights: np.ndarray | None,
    quantiles: np.ndarray,
) -> np.ndarray:
    """Compute weighted 1D empirical quantiles in ``O(N log N)`` time."""
    if len(values) == 0:
        return np.zeros(len(quantiles), dtype=np.float32)
    if weights is None:
        return np.quantile(values, quantiles).astype(np.float32)
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = np.maximum(weights[order].astype(np.float64, copy=False), 0.0)
    cdf = np.cumsum(w_sorted)
    tot = float(cdf[-1])
    if tot <= 0.0:
        return np.quantile(values, quantiles).astype(np.float32)
    cdf /= tot
    return np.interp(quantiles, cdf, v_sorted).astype(np.float32)


def _select_anchor_column(feature_cols: list[str], anchor_col: str | None = "auto") -> str | None:
    """
    Select the trailing log-demand baseline column used for ``base_margin`` anchoring.
    When ``anchor_col == "auto"``, selects the longest-window ``rolling_mean_<w>`` in ``feature_cols``
    (e.g. ``rolling_mean_28``), or ``None`` if no rolling mean feature is present.
    """
    if anchor_col is None or str(anchor_col).strip().lower() in ("none", ""):
        return None
    if anchor_col != "auto":
        return anchor_col if anchor_col in feature_cols else None

    candidates: list[tuple[int, str]] = []
    for c in feature_cols:
        m = _ROLLING_MEAN_RE.match(c)
        if m is not None:
            candidates.append((int(m.group(1)), c))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _fit_two_regime_margin_offsets(
    X_df: pd.DataFrame,
    y_transformed: np.ndarray,
    w_train: np.ndarray | None,
    quantiles: tuple[float, ...],
    anchor_col: str | None,
    anchor_is_log1p: bool = True,
    target_transform: str = "log1p",
) -> tuple[list[float], list[float], bool]:
    """
    Learn zero-baseline (``m <= 0``) and active-baseline (``m > 0``) quantile offsets on training data.
    """
    q_arr = np.asarray(quantiles, dtype=np.float64)
    if anchor_col is None or anchor_col not in X_df.columns:
        off_all = np.maximum(0.0, _weighted_empirical_quantiles(y_transformed, w_train, q_arr))
        return [float(x) for x in off_all], [float(x) for x in off_all], True

    raw_m = X_df[anchor_col].to_numpy(dtype=np.float32, copy=False)
    # Detect if `rolling_mean_<w>` was stored on raw scale (`apply_log_transformation=False`) vs log1p scale:
    if target_transform == "log1p" and not anchor_is_log1p:
        m_vec = np.log1p(np.maximum(raw_m, 0.0))
    elif target_transform == "none" and anchor_is_log1p:
        m_vec = np.expm1(np.maximum(raw_m, 0.0))
    else:
        m_vec = np.maximum(raw_m, 0.0)

    zero_mask = m_vec <= 1e-6
    pos_mask = ~zero_mask

    if np.any(zero_mask):
        w_z = w_train[zero_mask] if w_train is not None else None
        off_zero = np.maximum(0.0, _weighted_empirical_quantiles(y_transformed[zero_mask], w_z, q_arr))
    else:
        off_zero = np.zeros(len(q_arr), dtype=np.float32)

    if np.any(pos_mask):
        w_p = w_train[pos_mask] if w_train is not None else None
        resid_pos = y_transformed[pos_mask] - m_vec[pos_mask]
        off_pos = _weighted_empirical_quantiles(resid_pos, w_p, q_arr)
    else:
        off_pos = off_zero.copy()

    return [float(x) for x in off_zero], [float(x) for x in off_pos], bool(anchor_is_log1p)


def _compute_base_margin(
    X_df: pd.DataFrame,
    anchor_col: str | None,
    offset_zero: list[float] | None,
    offset_pos: list[float] | None,
    anchor_is_log1p: bool = True,
    target_transform: str = "log1p",
) -> np.ndarray | None:
    """Evaluate the ``(n_rows, n_quantiles)`` ``float32`` ``base_margin`` matrix for ``X_df``."""
    if offset_zero is None or offset_pos is None:
        return None
    off_z = np.asarray(offset_zero, dtype=np.float32)[None, :]
    off_p = np.asarray(offset_pos, dtype=np.float32)[None, :]
    n_rows = len(X_df)
    if anchor_col is None or anchor_col not in X_df.columns:
        return np.repeat(np.maximum(0.0, off_z), n_rows, axis=0)

    raw_m = X_df[anchor_col].to_numpy(dtype=np.float32, copy=False)
    if target_transform == "log1p" and not anchor_is_log1p:
        m_vec = np.log1p(np.maximum(raw_m, 0.0))
    elif target_transform == "none" and anchor_is_log1p:
        m_vec = np.expm1(np.maximum(raw_m, 0.0))
    else:
        m_vec = np.maximum(raw_m, 0.0)

    is_zero = (m_vec <= 1e-6)[:, None]
    bm = np.where(is_zero, off_z, m_vec[:, None] + off_p)
    return np.maximum(bm, 0.0).astype(np.float32, copy=False)


def _align_categorical_series(s: pd.Series, categories_idx: pd.Index) -> pd.Series:
    """
    Align ``s`` to a fixed string ``categories_idx`` without raising ``Pandas4Warning`` on unseen
    categories (unseen or null entries receive code ``-1``, which XGBoost treats as missing).
    """
    if isinstance(s.dtype, pd.CategoricalDtype):
        if s.cat.categories.equals(categories_idx):
            return s
        src_cats = pd.Index([str(c) for c in s.cat.categories], dtype="object")
        raw_codes = s.cat.codes.to_numpy(dtype=np.int32, copy=False)
        if src_cats.equals(categories_idx):
            return pd.Categorical.from_codes(raw_codes, categories=categories_idx)
        lut = categories_idx.get_indexer(src_cats).astype(np.int32)
        mapped = np.where(raw_codes >= 0, lut[np.maximum(raw_codes, 0)], -1)
        return pd.Categorical.from_codes(mapped, categories=categories_idx)

    na_mask = s.isna().to_numpy(copy=False)
    codes = categories_idx.get_indexer(s.astype(str)).astype(np.int32)
    if na_mask.any():
        codes = codes.copy()
        codes[na_mask] = -1
    return pd.Categorical.from_codes(codes, categories=categories_idx)


def prepare_xgboost_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    cat_categories: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Build an XGBoost-ready feature DataFrame with ``float32`` numerical columns and aligned string
    ``pd.Categorical`` columns for ``enable_categorical=True``.
    """
    cols = feature_cols + cat_feature_cols
    learned_cats: dict[str, list[str]] = {}
    out_cols: dict[str, Any] = {}

    for col in feature_cols:
        s = df[col]
        if s.dtype == np.float32:
            out_cols[col] = s
        else:
            out_cols[col] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, copy=False)

    for col in cat_feature_cols:
        s = df[col]
        if cat_categories is not None and col in cat_categories:
            cat_idx = pd.Index(cat_categories[col], dtype="object")
            out_cols[col] = _align_categorical_series(s, cat_idx)
            learned_cats[col] = list(cat_categories[col])
        else:
            if isinstance(s.dtype, pd.CategoricalDtype):
                str_cats = pd.Index([str(c) for c in s.cat.categories], dtype="object")
                if str_cats.is_unique:
                    raw_codes = s.cat.codes.to_numpy(dtype=np.int32, copy=False)
                    out_cols[col] = pd.Categorical.from_codes(raw_codes, categories=str_cats)
                    learned_cats[col] = [str(c) for c in str_cats]
                    continue
            na_mask = s.isna().to_numpy(copy=False)
            codes_raw, uniques = pd.factorize(s.astype(str), sort=False)
            codes = np.asarray(codes_raw, dtype=np.int32)
            if na_mask.any():
                codes = codes.copy()
                codes[na_mask] = -1
            cat_idx = pd.Index(uniques, dtype="object")
            out_cols[col] = pd.Categorical.from_codes(codes, categories=cat_idx)
            learned_cats[col] = [str(c) for c in cat_idx]

    X = pd.DataFrame(out_cols, index=df.index, columns=cols, copy=False)
    return X, learned_cats


def _normalize_xgboost_params(
    params: dict[str, Any] | None,
    quantiles: tuple[float, ...],
    has_eval: bool,
) -> tuple[dict[str, Any], int, int | None, bool | int]:
    """
    Normalize user-supplied parameters (supporting both native XGBoost names and common
    scikit-learn / CatBoost aliases) into ``(booster_params, num_boost_round, early_stopping_rounds, verbose_eval)``.
    """
    merged = {**DEFAULT_XGBOOST_PARAMS, **(params or {})}

    if "num_boost_round" in merged:
        num_boost_round = int(merged.pop("num_boost_round"))
        merged.pop("n_estimators", None)
        merged.pop("iterations", None)
    elif "iterations" in merged:
        num_boost_round = int(merged.pop("iterations"))
        merged.pop("n_estimators", None)
    else:
        num_boost_round = int(merged.pop("n_estimators", 1000))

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

    merged["device"] = resolve_xgboost_device(merged.get("device", "auto"))
    merged["tree_method"] = str(merged.get("tree_method", "hist"))
    merged["objective"] = "reg:quantileerror"
    merged["quantile_alpha"] = [float(q) for q in quantiles]
    merged.setdefault("verbosity", 0)

    return merged, num_boost_round, early_stopping_rounds, verbose_eval


@dataclass
class XGBoostBoosterBundle:
    """
    Lightweight wrapper around a fitted ``xgboost.Booster`` storing its ordered feature names,
    training categorical vocabularies, ``log1p`` equivariant target transformation metadata,
    two-regime ``base_margin`` offsets, and early-stopped ``best_iteration``.
    """

    booster: Any
    feature_names: list[str]
    cat_categories: dict[str, list[str]] = field(default_factory=dict)
    best_iteration: int = 0
    best_score: float | None = None
    device: str = "cpu"
    target_transform: str = "log1p"
    anchor_col: str | None = None
    anchor_is_log1p: bool = True
    offset_zero: list[float] | None = None
    offset_pos: list[float] | None = None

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


def train_xgboost_quantile_stacked(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    quantiles: list[float] | tuple[float, ...],
    w_train: np.ndarray | None = None,
    X_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    w_eval: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    target_transform: str = "log1p",
    anchor_col: str | None = "auto",
    anchor_is_log1p: bool = True,
) -> XGBoostBoosterBundle:
    """
    Fit a single global multi-horizon ``xgboost.Booster`` with ``objective="reg:quantileerror"``,
    ``multi_strategy="multi_output_tree"``, monotone-equivariant ``log1p`` target scaling, and
    two-regime ``base_margin`` anchoring on a pre-stacked ``(X_train, y_train)`` panel.
    """
    import xgboost as xgb

    t_mode = str(target_transform).strip().lower()
    if t_mode not in ("log1p", "none"):
        raise ValueError(f"target_transform must be 'log1p' or 'none', got {target_transform!r}.")

    levels = validate_quantile_levels(quantiles)
    has_eval = X_eval is not None and y_eval is not None and len(X_eval) > 0
    booster_params, num_boost_round, early_stopping_rounds, verbose_eval = _normalize_xgboost_params(
        params, levels, has_eval=has_eval
    )

    X_tr_prep, cat_categories = prepare_xgboost_features(X_train, feature_cols, cat_feature_cols)
    y_tr_raw = np.maximum(np.asarray(y_train, dtype=np.float32), 0.0)
    y_tr_f32 = np.log1p(y_tr_raw) if t_mode == "log1p" else y_tr_raw
    w_tr_f32 = np.asarray(w_train, dtype=np.float32) if w_train is not None else None

    resolved_anchor = _select_anchor_column(feature_cols, anchor_col=anchor_col)
    use_margin = anchor_col is not None and str(anchor_col).strip().lower() != "none"
    offset_zero: list[float] | None = None
    offset_pos: list[float] | None = None
    bm_tr: np.ndarray | None = None
    if use_margin:
        offset_zero, offset_pos, anchor_is_log1p = _fit_two_regime_margin_offsets(
            X_tr_prep,
            y_tr_f32,
            w_tr_f32,
            levels,
            anchor_col=resolved_anchor,
            anchor_is_log1p=anchor_is_log1p,
            target_transform=t_mode,
        )
        bm_tr = _compute_base_margin(
            X_tr_prep,
            anchor_col=resolved_anchor,
            offset_zero=offset_zero,
            offset_pos=offset_pos,
            anchor_is_log1p=anchor_is_log1p,
            target_transform=t_mode,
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
    if has_eval and X_eval is not None and y_eval is not None:
        X_ev_prep, _ = prepare_xgboost_features(
            X_eval, feature_cols, cat_feature_cols, cat_categories=cat_categories
        )
        y_ev_raw = np.maximum(np.asarray(y_eval, dtype=np.float32), 0.0)
        y_ev_f32 = np.log1p(y_ev_raw) if t_mode == "log1p" else y_ev_raw
        w_ev_f32 = np.asarray(w_eval, dtype=np.float32) if w_eval is not None else None
        bm_ev = (
            _compute_base_margin(
                X_ev_prep,
                anchor_col=resolved_anchor,
                offset_zero=offset_zero,
                offset_pos=offset_pos,
                anchor_is_log1p=anchor_is_log1p,
                target_transform=t_mode,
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

    return XGBoostBoosterBundle(
        booster=booster,
        feature_names=list(feature_cols) + list(cat_feature_cols),
        cat_categories=cat_categories,
        best_iteration=best_it,
        best_score=best_score,
        device=str(booster_params.get("device", "cpu")),
        target_transform=t_mode,
        anchor_col=resolved_anchor,
        anchor_is_log1p=anchor_is_log1p,
        offset_zero=offset_zero,
        offset_pos=offset_pos,
    )


def train_xgboost_quantile(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    target_col: str,
    quantiles: list[float] | tuple[float, ...],
    eval_df: pd.DataFrame | None = None,
    params: dict[str, Any] | None = None,
    weight_col: str | None = "sample_weight",
    target_transform: str = "log1p",
    anchor_col: str | None = "auto",
) -> XGBoostBoosterBundle:
    """
    Fit an ``XGBoostBoosterBundle`` with ``objective="reg:quantileerror"`` for a single target column.
    """
    w_train = (
        train_df[weight_col].to_numpy(dtype=np.float32)
        if (weight_col is not None and weight_col in train_df.columns)
        else None
    )
    has_eval = eval_df is not None and not eval_df.empty
    w_eval = (
        eval_df[weight_col].to_numpy(dtype=np.float32)
        if (has_eval and weight_col is not None and weight_col in eval_df.columns)
        else None
    )
    return train_xgboost_quantile_stacked(
        X_train=train_df,
        y_train=train_df[target_col].to_numpy(dtype=np.float32),
        feature_cols=feature_cols,
        cat_feature_cols=cat_feature_cols,
        quantiles=quantiles,
        w_train=w_train,
        X_eval=eval_df if has_eval else None,
        y_eval=eval_df[target_col].to_numpy(dtype=np.float32) if has_eval else None,
        w_eval=w_eval,
        params=params,
        target_transform=target_transform,
        anchor_col=anchor_col,
    )


def predict_xgboost_quantile(
    model: XGBoostBoosterBundle | Any,
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    batch_size: int = 500_000,
) -> np.ndarray:
    """
    Predict all quantiles for ``df`` in VRAM-bounded batches, invert ``log1p`` when enabled
    (exact by monotone equivariance of quantiles), and apply :func:`rearrange_quantiles` so the
    returned ``(n_obs, n_quantiles)`` matrix is guaranteed non-negative and non-decreasing.
    """
    import xgboost as xgb

    n_rows = len(df)
    if n_rows == 0:
        return np.empty((0, 0), dtype=float)

    if isinstance(model, XGBoostBoosterBundle):
        booster = model.booster
        cat_categories = model.cat_categories
        t_mode = model.target_transform
        anchor_col = model.anchor_col
        anchor_is_log1p = model.anchor_is_log1p
        offset_zero = model.offset_zero
        offset_pos = model.offset_pos
    else:
        booster = model
        cat_categories = None
        t_mode = "none"
        anchor_col = None
        anchor_is_log1p = True
        offset_zero = None
        offset_pos = None

    def _predict_chunk(sub_df: pd.DataFrame) -> np.ndarray:
        X_prep, _ = prepare_xgboost_features(
            sub_df, feature_cols, cat_feature_cols, cat_categories=cat_categories
        )
        bm = _compute_base_margin(
            X_prep,
            anchor_col=anchor_col,
            offset_zero=offset_zero,
            offset_pos=offset_pos,
            anchor_is_log1p=anchor_is_log1p,
            target_transform=t_mode,
        )
        dm = xgb.DMatrix(X_prep, base_margin=bm, enable_categorical=True)
        raw = np.asarray(booster.predict(dm), dtype=np.float64)
        del dm, bm, X_prep
        out = np.atleast_2d(raw).reshape(len(sub_df), -1)
        if t_mode == "log1p":
            out = np.expm1(np.clip(out, 0.0, 20.0))
        return out

    if n_rows <= batch_size:
        return rearrange_quantiles(_predict_chunk(df))

    chunks = [_predict_chunk(df.iloc[start : min(start + batch_size, n_rows)]) for start in range(0, n_rows, batch_size)]
    return rearrange_quantiles(np.vstack(chunks))


@dataclass
class XGBoostQuantileModel:
    """
    Serializable container holding fitted global multi-horizon ``XGBoostBoosterBundle`` models
    (one per partition group under ``GLOBAL_MODEL_KEY = "__global__"``) and its
    :class:`HorizonStackSpec` metadata.
    """

    quantiles: tuple[float, ...]
    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple, dict[str, XGBoostBoosterBundle]] = field(default_factory=dict)
    horizon_feature_cols: dict[str, list[str]] = field(default_factory=dict)
    horizon_cat_feature_cols: dict[str, list[str]] = field(default_factory=dict)
    stack_spec: HorizonStackSpec | None = None

    @property
    def is_global_multi_horizon(self) -> bool:
        """Return True when using the single-model stacked multi-horizon architecture."""
        return self.stack_spec is not None

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        """Normalize a scalar or tuple of group values into a canonical tuple of strings."""
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def features_for_target(self, target_col: str) -> tuple[list[str], list[str]]:
        """Return ``(numerical_cols, categorical_cols)`` used by ``target_col`` (or stacked model)."""
        if self.stack_spec is not None:
            return self.stack_spec.stacked_num_cols, self.stack_spec.stacked_cat_cols
        num_cols = self.horizon_feature_cols.get(target_col, self.feature_cols)
        cat_cols = self.horizon_cat_feature_cols.get(target_col, self.cat_feature_cols)
        return num_cols, cat_cols

    def quantile_cols(self, target_col: str) -> list[str]:
        """Return the ordered list of quantile column names for ``target_col``."""
        return [quantile_col_name(target_col, q) for q in self.quantiles]

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Return a tidy DataFrame of XGBoost feature importances across all groups."""
        rows = []
        for group_key, group_models in self.models.items():
            for target, bundle in group_models.items():
                label = "all_horizons" if target == GLOBAL_MODEL_KEY else target
                for feat, imp in zip(bundle.feature_names_, bundle.get_feature_importance(importance_type)):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, group_key)),
                            "target": label,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "xgboost") -> None:
        """Save all ``xgboost.Booster`` models as ``.ubj`` files plus ``<prefix>_meta.json`` in ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "architecture": "global_multi_horizon" if self.stack_spec is not None else "per_horizon",
            "quantiles": list(self.quantiles),
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "train_groups": self.train_groups,
            "horizon_feature_cols": self.horizon_feature_cols,
            "horizon_cat_feature_cols": self.horizon_cat_feature_cols,
            "stack_spec": self.stack_spec.to_dict() if self.stack_spec is not None else None,
            "models": [],
        }
        for group_key, group_models in self.models.items():
            group_str = "_".join(str(k) for k in group_key) or "all"
            for target, bundle in group_models.items():
                suffix = "global" if target == GLOBAL_MODEL_KEY else target
                file_name = f"{prefix}_{group_str}_{suffix}.ubj"
                bundle.booster.save_model(str(out_dir / file_name))
                meta["models"].append(
                    {
                        "group_key": [str(k) for k in group_key],
                        "target": target,
                        "file": file_name,
                        "feature_names": list(bundle.feature_names),
                        "cat_categories": bundle.cat_categories,
                        "best_iteration": bundle.get_best_iteration(),
                        "best_score": bundle.best_score,
                        "device": bundle.device,
                        "target_transform": bundle.target_transform,
                        "anchor_col": bundle.anchor_col,
                        "anchor_is_log1p": bundle.anchor_is_log1p,
                        "offset_zero": bundle.offset_zero,
                        "offset_pos": bundle.offset_pos,
                    }
                )
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "xgboost", device: str | None = "auto") -> "XGBoostQuantileModel":
        """Reconstruct an :class:`XGBoostQuantileModel` from ``<prefix>_meta.json`` and ``.ubj`` files."""
        import xgboost as xgb

        out_dir = Path(out_dir)
        with open(out_dir / f"{prefix}_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        stack_spec_raw = meta.get("stack_spec")
        stack_spec = HorizonStackSpec.from_dict(stack_spec_raw) if stack_spec_raw is not None else None
        obj = cls(
            tuple(meta["quantiles"]),
            meta["target_cols"],
            meta["feature_cols"],
            meta["cat_feature_cols"],
            meta["train_groups"],
            horizon_feature_cols=meta.get("horizon_feature_cols", {}),
            horizon_cat_feature_cols=meta.get("horizon_cat_feature_cols", {}),
            stack_spec=stack_spec,
        )
        resolved_dev = resolve_xgboost_device(device)
        for entry in meta["models"]:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / entry["file"]))
            bst.set_param({"device": resolved_dev})
            default_fnames = (
                stack_spec.stacked_num_cols + stack_spec.stacked_cat_cols
                if stack_spec is not None
                else list(meta["feature_cols"]) + list(meta["cat_feature_cols"])
            )
            bundle = XGBoostBoosterBundle(
                booster=bst,
                feature_names=list(entry.get("feature_names", default_fnames)),
                cat_categories={str(k): list(v) for k, v in entry.get("cat_categories", {}).items()},
                best_iteration=int(entry.get("best_iteration", max(0, bst.num_boosted_rounds() - 1))),
                best_score=entry.get("best_score"),
                device=resolved_dev,
                target_transform=str(entry.get("target_transform", "none")),
                anchor_col=entry.get("anchor_col"),
                anchor_is_log1p=bool(entry.get("anchor_is_log1p", True)),
                offset_zero=entry.get("offset_zero"),
                offset_pos=entry.get("offset_pos"),
            )
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = bundle
        return obj


@register_forecaster("xgboost")
class XGBoostQuantileForecaster(ProbabilisticForecaster):
    """
    GPU-accelerated Single Global Multi-Horizon XGBoost quantile forecaster (`reg:quantileerror`).

    What it does
    ------------
    - **Training (`fit`)**:
      Stacks all ``H`` horizons (`target_t_plus_0 .. target_t_plus_{H-1}`) into a unified panel
      with target-day-aligned covariates (`HorizonStackSpec`), transforms targets via monotone-
      equivariant ``log1p`` scaling with per-row two-regime ``base_margin`` anchoring, builds a
      compact ``QuantileDMatrix`` (`enable_categorical=True`), and fits **one joint vector-leaf
      multi-quantile `xgboost.Booster` (`multi_strategy="multi_output_tree"`)** per partition group
      on CUDA GPU (when available) or CPU.
    - **Prediction (`predict`)**:
      Evaluates all ``H`` horizons and all ``K`` quantiles in a batched pass, inverts ``log1p``
      via ``expm1``, guarantees non-negative monotone quantiles (`rearrange_quantiles`), and
      computes the implied discrete mean (`<target>_mu`) via `quantiles_to_mean`.
    - **Lead-Time Propagation (`compute_ddlt`)**:
      Propagates the multi-quantile grids through `DDLTCalculator.from_quantiles_group`.
    - **Persistence (`save` / `load`)**:
      Saves `.ubj` model binaries alongside `xgboost_meta.json`, `forecaster_meta.json`,
      `feature_spec.json`, and `series_metadata.csv` for `load_forecaster` / `predict_from_raw`.
    """

    forecaster_type = "xgboost"

    def __init__(
        self,
        quantiles: tuple[float, ...] | list[float] = DEFAULT_QUANTILES,
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        xgboost_params: dict[str, Any] | None = None,
        tol: float = 1e-4,
        restrict_future_leads: bool = False,
        velocity_tiers: bool | str = False,
        horizon_subsample_frac: float = 1.0,
        stacked_zero_subsample_frac: float = 0.25,
        target_transform: str = "log1p",
        anchor_col: str | None = "auto",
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
        if str(target_transform).strip().lower() not in ("log1p", "none"):
            raise ValueError(
                f"target_transform must be 'log1p' or 'none', got {target_transform!r}."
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
        self.xgboost_params = xgboost_params
        self.tol = tol
        self.restrict_future_leads = restrict_future_leads
        self.velocity_tiers = velocity_tiers
        self.horizon_subsample_frac = float(horizon_subsample_frac)
        self.stacked_zero_subsample_frac = float(stacked_zero_subsample_frac)
        self.target_transform = str(target_transform).strip().lower()
        self.anchor_col = anchor_col
        self.model: XGBoostQuantileModel | None = None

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

    def fit(self, ts: "DiscreteTimeSeries") -> XGBoostQuantileModel:
        """
        Train a single global multi-horizon ``XGBoostBoosterBundle`` per partition group across
        all stacked horizons ``target_t_plus_0 .. target_t_plus_{H-1}``.
        """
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
        anchor_is_log1p = bool(getattr(ts.feature_spec, "apply_log_transformation", True))

        result = XGBoostQuantileModel(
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
        raw_params = self.xgboost_params or {}
        resolved_device = resolve_xgboost_device(raw_params.get("device", raw_params.get("task_type", "auto")))
        multi_strat = str(raw_params.get("multi_strategy", DEFAULT_XGBOOST_PARAMS["multi_strategy"]))
        logger.info(
            "Starting Global Multi-Horizon XGBoost training (device=%s, multi_strategy=%s, transform=%s, %d quantiles, %d group(s), %d stacked horizon(s), %d num features, %d cat features, zero_subsample=%.2f)...",
            resolved_device,
            multi_strat,
            self.target_transform,
            len(self.quantiles),
            len(groups),
            len(ts.target_cols),
            len(s_num_cols),
            len(s_cat_cols),
            self.stacked_zero_subsample_frac,
        )

        base_seed = int(raw_params.get("seed", raw_params.get("random_seed", 42)))
        for group_values, group_df in groups:
            g_t0 = time.perf_counter()
            key = XGBoostQuantileModel.group_key(group_values) if partition_cols else ()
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
                "Training Global XGBoost model for group %s across %d horizons: %d stacked train rows, %d stacked validation rows...",
                key or "(all)",
                len(stack_spec.target_cols),
                len(X_train),
                0 if X_val is None else len(X_val),
            )
            xgb_bundle = train_xgboost_quantile_stacked(
                X_train=X_train,
                y_train=y_train,
                feature_cols=s_num_cols,
                cat_feature_cols=s_cat_cols,
                quantiles=self.quantiles,
                w_train=w_train,
                X_eval=X_val,
                y_eval=y_val,
                w_eval=w_val,
                params=self.xgboost_params,
                target_transform=self.target_transform,
                anchor_col=self.anchor_col,
                anchor_is_log1p=anchor_is_log1p,
            )
            del X_train, y_train, w_train, X_val, y_val, w_val
            gc.collect()

            result.models[key] = {GLOBAL_MODEL_KEY: xgb_bundle}
            logger.info(
                "Completed Global XGBoost model for group %s in %.2fs (best iteration: %d, anchor_col=%s)",
                key or "(all)",
                time.perf_counter() - g_t0,
                xgb_bundle.get_best_iteration(),
                xgb_bundle.anchor_col,
            )

        self.model = result
        logger.info("Finished Global Multi-Horizon XGBoost training in %.2fs", time.perf_counter() - t0)
        return result

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: XGBoostQuantileModel | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """
        Generate quantile forecast columns (`<target>_q<level>`) and implied discrete
        mean columns (`<target>_mu`) across all horizons in a batched pass per group.
        """
        t0 = time.perf_counter()
        xgb_container = model if model is not None else self.model
        if xgb_container is None:
            raise ValueError("XGBoostQuantileForecaster has not been fitted yet.")

        test_data, target_cols, _, _ = self._resolve_inference_inputs(
            ts=ts,
            df=df,
            period=period,
            fallback_target_cols=xgb_container.target_cols,
            fallback_feature_cols=xgb_container.feature_cols,
        )
        levels = np.asarray(xgb_container.quantiles, dtype=np.float64)
        for tier_col in ("velocity_tier", "demand_regime"):
            if tier_col in xgb_container.train_groups and tier_col not in test_data.columns:
                test_data[tier_col] = 2 if tier_col == "demand_regime" else 0
        if (
            "demand_regime_name" in xgb_container.train_groups
            or "demand_regime_name" in xgb_container.cat_feature_cols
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
            "Generating XGBoost quantile predictions for %d rows across %d horizons (%d quantiles)...",
            len(test_data),
            len(xgb_container.target_cols),
            len(levels),
        )
        preds = {target: np.full((len(test_data), len(levels)), np.nan) for target in xgb_container.target_cols}

        if len(test_data) > 0:
            if xgb_container.train_groups:
                groups = test_data.groupby(xgb_container.train_groups, observed=True).indices
            else:
                groups = {(): np.arange(len(test_data))}

            for group_values, idx in groups.items():
                if len(idx) == 0:
                    continue
                key = xgb_container.group_key(group_values) if xgb_container.train_groups else ()
                group_models = xgb_container.models.get(key)
                if group_models is None and xgb_container.train_groups:
                    tier_indices = [
                        i
                        for i, c in enumerate(xgb_container.train_groups)
                        if c in ("velocity_tier", "demand_regime", "demand_regime_name")
                    ]
                    if tier_indices:
                        t_idx = tier_indices[-1]
                        for cand in ("1", "0", "2", "3", "intermittent", "lumpy", "erratic", "smooth"):
                            cand_key = list(key)
                            cand_key[t_idx] = cand
                            group_models = xgb_container.models.get(tuple(cand_key))
                            if group_models is not None:
                                break
                if group_models is None:
                    logger.warning("No XGBoost model available for group %s; skipping %d rows", key, len(idx))
                    continue

                group_df = test_data.iloc[idx]
                stack_spec = getattr(xgb_container, "stack_spec", None)
                if stack_spec is not None and GLOBAL_MODEL_KEY in group_models:
                    xgb_bundle = group_models[GLOBAL_MODEL_KEY]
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
                    stacked_preds = predict_xgboost_quantile(
                        xgb_bundle, X_stacked, s_num_cols, s_cat_cols
                    )
                    del X_stacked
                    for h_i, target in enumerate(stack_spec.target_cols):
                        preds[target][idx] = stacked_preds[h_i * m_rows : (h_i + 1) * m_rows]
                else:
                    for target, xgb_bundle in group_models.items():
                        h_num_cols, h_cat_cols = xgb_container.features_for_target(target)
                        preds[target][idx] = predict_xgboost_quantile(
                            xgb_bundle, group_df, h_num_cols, h_cat_cols
                        )

        schema = ForecastSchema(
            target_cols=xgb_container.target_cols,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=xgb_container.quantiles,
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

        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(xgb_container.target_cols))
        schema.attach(test_data)
        logger.info("XGBoost predictions and distribution means completed in %.2fs", time.perf_counter() - t0)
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
        model: XGBoostQuantileModel | None = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        Generate XGBoost quantile predictions and propagate them through
        `DDLTCalculator.from_quantiles_group` across all `lead_time_keys` groups.
        """
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        xgb_container = model if model is not None else self.model
        if xgb_container is None:
            raise ValueError("XGBoostQuantileForecaster has not been fitted yet.")

        schema = ForecastSchema(
            target_cols=xgb_container.target_cols,
            representation=ForecastRepresentation.QUANTILES,
            quantiles=xgb_container.quantiles,
            forecaster_type=self.forecaster_type,
        )
        if df is not None and period is None and schema.has_predictions(df):
            predictions = df.copy()
        else:
            predictions = self.predict(ts, df=df, model=xgb_container, period=period)
        _, target_cols, _, period_col = self._resolve_inference_inputs(
            ts=ts,
            df=predictions,
            fallback_target_cols=xgb_container.target_cols,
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
                xgb_container.quantiles,
                return_distribution=return_distribution,
                pred_first_period=eff_first,
                period_col=period_col,
            ),
        )

    def save(self, out_dir: Path | str, prefix: str = "xgboost") -> Path:
        """Persist the fitted `XGBoostQuantileForecaster` bundle to `out_dir`."""
        if self.model is None:
            raise ValueError("XGBoostQuantileForecaster has not been fitted yet.")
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
                "xgboost_params": self.xgboost_params,
                "tol": self.tol,
                "restrict_future_leads": self.restrict_future_leads,
                "velocity_tiers": self.velocity_tiers,
                "horizon_subsample_frac": self.horizon_subsample_frac,
                "stacked_zero_subsample_frac": self.stacked_zero_subsample_frac,
                "target_transform": self.target_transform,
                "anchor_col": self.anchor_col,
                "prefix": prefix,
            },
        )
        self.model.save(out_path, prefix=prefix)
        return out_path

    @classmethod
    def load(
        cls,
        out_dir: Path | str,
        prefix: str = "xgboost",
        device: str | None = "auto",
    ) -> "XGBoostQuantileForecaster":
        """Restore a fitted `XGBoostQuantileForecaster` from `out_dir`."""
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        saved_prefix = meta.get("prefix", prefix)
        xgb_model = XGBoostQuantileModel.load(out_path, prefix=saved_prefix, device=device)
        inferred_vel: bool | str = False
        if "demand_regime" in xgb_model.train_groups:
            inferred_vel = "demand_regime"
        elif "demand_regime_name" in xgb_model.train_groups:
            inferred_vel = "demand_regime_name"
        elif "velocity_tier" in xgb_model.train_groups:
            inferred_vel = True
        default_t_mode = "log1p"
        for g_models in xgb_model.models.values():
            for bnd in g_models.values():
                default_t_mode = bnd.target_transform
                break
            break
        forecaster = cls(
            quantiles=xgb_model.quantiles,
            train_groups=meta.get(
                "train_groups",
                [
                    c
                    for c in xgb_model.train_groups
                    if c not in ("velocity_tier", "demand_regime", "demand_regime_name")
                ],
            ),
            extra_cat_cols=tuple(meta.get("extra_cat_cols", ("item_id", "dept_id", "cat_id"))),
            num_valid_periods=int(meta.get("num_valid_periods", meta.get("num_valid_days", 28))),
            max_train_periods=meta.get("max_train_periods", meta.get("max_train_days")),
            xgboost_params=meta.get("xgboost_params"),
            tol=float(meta.get("tol", 1e-4)),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            velocity_tiers=meta.get("velocity_tiers", inferred_vel),
            horizon_subsample_frac=float(meta.get("horizon_subsample_frac", 1.0)),
            stacked_zero_subsample_frac=float(meta.get("stacked_zero_subsample_frac", 0.25)),
            target_transform=str(meta.get("target_transform", default_t_mode)),
            anchor_col=meta.get("anchor_col", "auto"),
        )
        forecaster.model = xgb_model
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(xgb_model.target_cols)
            forecaster.feature_cols_ = list(xgb_model.feature_cols)
            forecaster.cat_feature_cols_ = list(xgb_model.cat_feature_cols)
        return forecaster
