"""CUDA detection, feature preparation, two-regime base_margin, and booster train/predict helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import logging
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from opti_stock.distributions.quantile import (
    DEFAULT_QUANTILES,
    rearrange_quantiles,
    validate_quantile_levels,
)
from opti_stock.models.catboost_quantile import (
    HorizonStackSpec,
    build_stacked_horizon_frame,
    stacked_fit_valid_indices,
)

logger = logging.getLogger(__name__)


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
