r"""
GPU-accelerated single-model multi-horizon XGBoost conditional mean forecaster (`models/xgboost_mean.py`).

What this module does
---------------------
Provides :class:`XGBoostMeanForecaster` (and its serializable container :class:`XGBoostMeanModel`)
using the exact same target-day-aligned stacked multi-horizon panel (:class:`HorizonStackSpec`)
and GPU ``QuantileDMatrix`` pipeline as :class:`XGBoostQuantileForecaster`, but trained strictly
to predict the **unbiased conditional expectation** $\hat{\mu}_{i, t+h} = \mathbb{E}[Y_{i, t+h} \mid X_{i, t, h}]$
for downstream consumption by **King's Formula** cycle-stock + Gaussian safety-stock policies
and multi-product newsvendor solvers (:func:`solve_multi_product_newsvendor_kings`).

Why Poisson Deviance + Two-Regime Multiplicative ``base_margin`` Anchoring
--------------------------------------------------------------------------
1. **Zero Jensen Transformation Bias (Proper Mean Scoring Rule)**:
   Fitting ``reg:squarederror`` on ``log1p(Y)`` and inverting with ``expm1`` estimates the
   conditional geometric mean rather than $\mathbb{E}[Y \mid X]$, severely under-forecasting skewed
   and intermittent retail demand. By Bregman divergence theory (Gneiting, 2011), **Poisson deviance**
   (``objective="count:poisson"``, default), **Tweedie deviance** (``objective="reg:tweedie"``),
   and raw-scale squared error (``objective="reg:squarederror"``) are strictly consistent proper
   scoring rules for the true conditional mean $\mathbb{E}[Y \mid X]$ regardless of overdispersion
   or zero-inflation.
2. **Scale-Free Log-Link Optimization Across Heterogeneous Assortments**:
   Under ``count:poisson`` (log link $\hat{\mu} = \exp(\eta)$), anchoring each row's initial log-scale
   ``base_margin`` to its trailing demand baseline ($b_i = \operatorname{expm1}(\text{rolling\_mean\_28}_i)$
   for active rows calibrated by $r_+ = \frac{\sum w_i y_i}{\sum w_i b_i}$, and $\log \bar{y}_0$ for
   zero-history rows) satisfies the global first-order balance condition $\sum w_i (\hat{\mu}_i - y_i) = 0$
   at tree 0 while placing 0.02/day long-tail SKUs and 80/day staple SKUs on their exact unit scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import logging
from pathlib import Path
import time
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from probabilistic_modeling.models.catboost_quantile import (
    GLOBAL_MODEL_KEY,
    HorizonStackSpec,
    build_stacked_horizon_frame,
    stacked_fit_valid_indices,
)
from probabilistic_modeling.models.base import (
    PointForecaster,
    register_forecaster,
)
from probabilistic_modeling.models.contracts import ForecastRepresentation, ForecastSchema
from probabilistic_modeling.models.metrics import compute_forecasting_metrics
from probabilistic_modeling.models.xgboost_quantile import (
    _select_anchor_column,
    prepare_xgboost_features,
    resolve_xgboost_device,
)

if TYPE_CHECKING:
    from probabilistic_modeling.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)

SUPPORTED_MEAN_OBJECTIVES: tuple[str, ...] = (
    "count:poisson",
    "reg:tweedie",
    "reg:squarederror",
)

DEFAULT_XGBOOST_MEAN_PARAMS: dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.08,
    "max_depth": 6,
    "reg_lambda": 3.0,
    "min_child_weight": 5.0,
    "max_delta_step": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "max_bin": 256,
    "max_cat_to_onehot": 16,
    "tree_method": "hist",
    "device": "auto",
    "early_stopping_rounds": 50,
    "seed": 42,
    "nthread": -1,
    "verbose_eval": 100,
}


def _is_log_link_objective(objective: str) -> bool:
    return objective in ("count:poisson", "reg:tweedie")


def _extract_raw_baseline(
    X_df: pd.DataFrame,
    anchor_col: str | None,
    anchor_is_log1p: bool,
) -> np.ndarray | None:
    if anchor_col is None or anchor_col not in X_df.columns:
        return None
    raw_m = X_df[anchor_col].to_numpy(dtype=np.float64, copy=False)
    raw_m = np.nan_to_num(raw_m, nan=0.0, posinf=0.0, neginf=0.0)
    if anchor_is_log1p:
        return np.expm1(np.clip(raw_m, 0.0, 20.0))
    return np.maximum(raw_m, 0.0)


def _fit_mean_margin_calibration(
    X_df: pd.DataFrame,
    y_raw: np.ndarray,
    w_train: np.ndarray | None,
    anchor_col: str | None,
    anchor_is_log1p: bool,
) -> tuple[float, float]:
    """
    Calibrate zero-regime mean ``mean_zero`` (where trailing baseline <= 1e-6) and active-regime
    multiplicative scale ``scale_pos`` (where trailing baseline > 1e-6) on training observations.
    """
    y64 = np.maximum(np.asarray(y_raw, dtype=np.float64), 0.0)
    w64 = (
        np.maximum(np.asarray(w_train, dtype=np.float64), 0.0)
        if w_train is not None
        else np.ones(len(y64), dtype=np.float64)
    )
    tot_w = float(np.sum(w64))
    global_mean = max(float(np.dot(w64, y64) / tot_w) if tot_w > 0.0 else 0.1, 1e-4)

    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None:
        return global_mean, 1.0

    zero_mask = b_vec <= 1e-6
    pos_mask = ~zero_mask

    if np.any(zero_mask):
        wz = w64[zero_mask]
        wz_sum = float(np.sum(wz))
        mean_zero = max(float(np.dot(wz, y64[zero_mask]) / wz_sum) if wz_sum > 0.0 else global_mean, 1e-4)
    else:
        mean_zero = global_mean

    if np.any(pos_mask):
        wp = w64[pos_mask]
        denom = float(np.dot(wp, b_vec[pos_mask]))
        num = float(np.dot(wp, y64[pos_mask]))
        scale_pos = float(np.clip(num / denom, 0.05, 20.0)) if denom > 1e-9 and num > 0.0 else 1.0
    else:
        scale_pos = 1.0

    return float(mean_zero), float(scale_pos)


def _compute_mean_base_margin(
    X_df: pd.DataFrame,
    anchor_col: str | None,
    anchor_is_log1p: bool,
    mean_zero: float | None,
    scale_pos: float | None,
    objective: str,
) -> np.ndarray | None:
    """
    Evaluate 1D ``float32`` ``base_margin`` vector for ``X_df`` on log scale (for ``count:poisson``
    and ``reg:tweedie``) or raw count scale (for ``reg:squarederror``).
    """
    if mean_zero is None or scale_pos is None:
        return None
    n_rows = len(X_df)
    mz = max(float(mean_zero), 1e-5)
    sp = max(float(scale_pos), 1e-4)
    b_vec = _extract_raw_baseline(X_df, anchor_col, anchor_is_log1p)
    if b_vec is None:
        pred0 = np.full(n_rows, mz, dtype=np.float64)
    else:
        pred0 = np.where(b_vec <= 1e-6, mz, np.maximum(sp * b_vec, 1e-5))

    if _is_log_link_objective(objective):
        return np.log(pred0).astype(np.float32, copy=False)
    return pred0.astype(np.float32, copy=False)


def _normalize_xgboost_mean_params(
    params: dict[str, Any] | None,
    objective: str,
    has_eval: bool,
) -> tuple[dict[str, Any], int, int | None, bool | int]:
    merged = {**DEFAULT_XGBOOST_MEAN_PARAMS, **(params or {})}
    if objective not in SUPPORTED_MEAN_OBJECTIVES:
        raise ValueError(
            f"Unsupported mean objective {objective!r}. Choose from {list(SUPPORTED_MEAN_OBJECTIVES)}."
        )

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
        merged["reg_lambda"] = float(merged.pop("reg_lambda" if "reg_lambda" in merged else "l2_leaf_reg"))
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
    merged["objective"] = objective
    if objective == "reg:tweedie":
        merged.setdefault("tweedie_variance_power", 1.3)
    if objective == "reg:squarederror":
        merged.pop("max_delta_step", None)
    merged.setdefault("verbosity", 0)

    return merged, num_boost_round, early_stopping_rounds, verbose_eval


@dataclass
class XGBoostMeanBoosterBundle:
    """Wrapper around a fitted conditional-mean ``xgboost.Booster`` and its ``base_margin`` metadata."""

    booster: Any
    feature_names: list[str]
    cat_categories: dict[str, list[str]] = field(default_factory=dict)
    best_iteration: int = 0
    best_score: float | None = None
    device: str = "cpu"
    objective: str = "count:poisson"
    anchor_col: str | None = None
    anchor_is_log1p: bool = True
    mean_zero: float | None = None
    scale_pos: float | None = None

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


def train_xgboost_mean_stacked(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    w_train: np.ndarray | None = None,
    X_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    w_eval: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    objective: str = "count:poisson",
    anchor_col: str | None = "auto",
    anchor_is_log1p: bool = True,
) -> XGBoostMeanBoosterBundle:
    """Fit a single global multi-horizon conditional-mean ``xgboost.Booster`` on stacked horizons."""
    import xgboost as xgb

    has_eval = X_eval is not None and y_eval is not None and len(X_eval) > 0
    booster_params, num_boost_round, early_stopping_rounds, verbose_eval = _normalize_xgboost_mean_params(
        params, objective=objective, has_eval=has_eval
    )

    X_tr_prep, cat_categories = prepare_xgboost_features(X_train, feature_cols, cat_feature_cols)
    y_tr_f32 = np.maximum(np.asarray(y_train, dtype=np.float32), 0.0)
    w_tr_f32 = np.asarray(w_train, dtype=np.float32) if w_train is not None else None

    resolved_anchor = _select_anchor_column(feature_cols, anchor_col=anchor_col)
    use_margin = anchor_col is not None and str(anchor_col).strip().lower() != "none"
    mean_zero: float | None = None
    scale_pos: float | None = None
    bm_tr: np.ndarray | None = None
    if use_margin:
        mean_zero, scale_pos = _fit_mean_margin_calibration(
            X_tr_prep,
            y_tr_f32,
            w_tr_f32,
            anchor_col=resolved_anchor,
            anchor_is_log1p=anchor_is_log1p,
        )
        bm_tr = _compute_mean_base_margin(
            X_tr_prep,
            anchor_col=resolved_anchor,
            anchor_is_log1p=anchor_is_log1p,
            mean_zero=mean_zero,
            scale_pos=scale_pos,
            objective=objective,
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
        y_ev_f32 = np.maximum(np.asarray(y_eval, dtype=np.float32), 0.0)
        w_ev_f32 = np.asarray(w_eval, dtype=np.float32) if w_eval is not None else None
        bm_ev = (
            _compute_mean_base_margin(
                X_ev_prep,
                anchor_col=resolved_anchor,
                anchor_is_log1p=anchor_is_log1p,
                mean_zero=mean_zero,
                scale_pos=scale_pos,
                objective=objective,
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

    return XGBoostMeanBoosterBundle(
        booster=booster,
        feature_names=list(feature_cols) + list(cat_feature_cols),
        cat_categories=cat_categories,
        best_iteration=best_it,
        best_score=best_score,
        device=str(booster_params.get("device", "cpu")),
        objective=objective,
        anchor_col=resolved_anchor,
        anchor_is_log1p=anchor_is_log1p,
        mean_zero=mean_zero,
        scale_pos=scale_pos,
    )


def predict_xgboost_mean(
    model: XGBoostMeanBoosterBundle,
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    batch_size: int = 500_000,
) -> np.ndarray:
    """Predict non-negative conditional mean demand ``E[Y | X]`` in VRAM-bounded batches."""
    import xgboost as xgb

    n_rows = len(df)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)

    def _predict_chunk(sub_df: pd.DataFrame) -> np.ndarray:
        X_prep, _ = prepare_xgboost_features(
            sub_df, feature_cols, cat_feature_cols, cat_categories=model.cat_categories
        )
        bm = _compute_mean_base_margin(
            X_prep,
            anchor_col=model.anchor_col,
            anchor_is_log1p=model.anchor_is_log1p,
            mean_zero=model.mean_zero,
            scale_pos=model.scale_pos,
            objective=model.objective,
        )
        dm = xgb.DMatrix(X_prep, base_margin=bm, enable_categorical=True)
        raw = np.asarray(model.booster.predict(dm), dtype=np.float64).ravel()
        del dm, bm, X_prep
        return np.maximum(0.0, np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0))

    if n_rows <= batch_size:
        return _predict_chunk(df)
    return np.concatenate(
        [_predict_chunk(df.iloc[start : min(start + batch_size, n_rows)]) for start in range(0, n_rows, batch_size)]
    )


@dataclass
class XGBoostMeanModel:
    """Serializable container holding fitted global multi-horizon ``XGBoostMeanBoosterBundle`` models."""

    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    objective: str = "count:poisson"
    models: dict[tuple, dict[str, XGBoostMeanBoosterBundle]] = field(default_factory=dict)
    stack_spec: HorizonStackSpec | None = None

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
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

    def save(self, out_dir: Path | str, prefix: str = "xgboost_mean") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "architecture": "global_multi_horizon" if self.stack_spec is not None else "per_horizon",
            "objective": self.objective,
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "train_groups": self.train_groups,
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
                        "objective": bundle.objective,
                        "anchor_col": bundle.anchor_col,
                        "anchor_is_log1p": bundle.anchor_is_log1p,
                        "mean_zero": bundle.mean_zero,
                        "scale_pos": bundle.scale_pos,
                    }
                )
        with open(out_dir / f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(
        cls,
        out_dir: Path | str,
        prefix: str = "xgboost_mean",
        device: str | None = "auto",
    ) -> "XGBoostMeanModel":
        import xgboost as xgb

        out_dir = Path(out_dir)
        with open(out_dir / f"{prefix}_meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        stack_spec_raw = meta.get("stack_spec")
        stack_spec = HorizonStackSpec.from_dict(stack_spec_raw) if stack_spec_raw is not None else None
        obj = cls(
            target_cols=meta["target_cols"],
            feature_cols=meta["feature_cols"],
            cat_feature_cols=meta["cat_feature_cols"],
            train_groups=meta["train_groups"],
            objective=str(meta.get("objective", "count:poisson")),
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
            bundle = XGBoostMeanBoosterBundle(
                booster=bst,
                feature_names=list(entry.get("feature_names", default_fnames)),
                cat_categories={str(k): list(v) for k, v in entry.get("cat_categories", {}).items()},
                best_iteration=int(entry.get("best_iteration", max(0, bst.num_boosted_rounds() - 1))),
                best_score=entry.get("best_score"),
                device=resolved_dev,
                objective=str(entry.get("objective", obj.objective)),
                anchor_col=entry.get("anchor_col"),
                anchor_is_log1p=bool(entry.get("anchor_is_log1p", True)),
                mean_zero=entry.get("mean_zero"),
                scale_pos=entry.get("scale_pos"),
            )
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = bundle
        return obj


@register_forecaster("xgboost_mean")
class XGBoostMeanForecaster(PointForecaster):
    """
    GPU-accelerated Single Global Multi-Horizon XGBoost Conditional Mean Forecaster.

    Predicts daily expected demand ``<target>_mu`` across all horizons ``target_t_plus_0 .. target_t_plus_{H-1}``
    using Poisson deviance (``objective="count:poisson"`` by default) with two-regime multiplicative
    ``base_margin`` anchoring, designed for hybrid **XGBoost Mean + King's Formula** inventory
    control and multi-product newsvendor optimization.
    """

    forecaster_type = "xgboost_mean"

    def __init__(
        self,
        objective: str = "count:poisson",
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        xgboost_params: dict[str, Any] | None = None,
        restrict_future_leads: bool = False,
        velocity_tiers: bool | str = False,
        horizon_subsample_frac: float = 1.0,
        stacked_zero_subsample_frac: float = 0.25,
        anchor_col: str | None = "auto",
        *,
        num_valid_days: int | None = None,
        max_train_days: int | None = None,
    ):
        super().__init__()
        if objective not in SUPPORTED_MEAN_OBJECTIVES:
            raise ValueError(
                f"objective must be one of {list(SUPPORTED_MEAN_OBJECTIVES)}, got {objective!r}."
            )
        if not (0.0 < float(horizon_subsample_frac) <= 1.0):
            raise ValueError(f"horizon_subsample_frac must be in (0.0, 1.0], got {horizon_subsample_frac}.")
        if not (0.0 < float(stacked_zero_subsample_frac) <= 1.0):
            raise ValueError(
                f"stacked_zero_subsample_frac must be in (0.0, 1.0], got {stacked_zero_subsample_frac}."
            )
        eff_valid = int(num_valid_days) if num_valid_days is not None else int(num_valid_periods)
        eff_max_train = max_train_days if max_train_days is not None else max_train_periods
        self.objective = str(objective)
        self.train_groups = list(train_groups) if train_groups else []
        self.extra_cat_cols = tuple(extra_cat_cols)
        self.num_valid_periods = eff_valid
        self.num_valid_days = eff_valid
        self.max_train_periods = eff_max_train
        self.max_train_days = eff_max_train
        self.xgboost_params = xgboost_params
        self.restrict_future_leads = bool(restrict_future_leads)
        self.velocity_tiers = velocity_tiers
        self.horizon_subsample_frac = float(horizon_subsample_frac)
        self.stacked_zero_subsample_frac = float(stacked_zero_subsample_frac)
        self.anchor_col = anchor_col
        self.model: XGBoostMeanModel | None = None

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
            raise ValueError(f"Unsupported velocity_tiers='{self.velocity_tiers}'.")
        return "velocity_tier"

    def fit(self, ts: "DiscreteTimeSeries") -> XGBoostMeanModel:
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

        result = XGBoostMeanModel(
            target_cols=list(ts.target_cols),
            feature_cols=feature_cols,
            cat_feature_cols=cat_cols,
            train_groups=partition_cols,
            objective=self.objective,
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
        logger.info(
            "Starting Global Multi-Horizon XGBoost Mean training (device=%s, objective=%s, %d group(s), %d stacked horizon(s), %d num features, %d cat features, zero_subsample=%.2f)...",
            resolved_device,
            self.objective,
            len(groups),
            len(ts.target_cols),
            len(s_num_cols),
            len(s_cat_cols),
            self.stacked_zero_subsample_frac,
        )

        base_seed = int(raw_params.get("seed", raw_params.get("random_seed", 42)))
        for group_values, group_df in groups:
            g_t0 = time.perf_counter()
            key = XGBoostMeanModel.group_key(group_values) if partition_cols else ()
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
                "Training Global XGBoost Mean model for group %s across %d horizons: %d stacked train rows, %d stacked validation rows...",
                key or "(all)",
                len(stack_spec.target_cols),
                len(X_train),
                0 if X_val is None else len(X_val),
            )
            bundle = train_xgboost_mean_stacked(
                X_train=X_train,
                y_train=y_train,
                feature_cols=s_num_cols,
                cat_feature_cols=s_cat_cols,
                w_train=w_train,
                X_eval=X_val,
                y_eval=y_val,
                w_eval=w_val,
                params=self.xgboost_params,
                objective=self.objective,
                anchor_col=self.anchor_col,
                anchor_is_log1p=anchor_is_log1p,
            )
            del X_train, y_train, w_train, X_val, y_val, w_val
            gc.collect()

            result.models[key] = {GLOBAL_MODEL_KEY: bundle}
            logger.info(
                "Completed Global XGBoost Mean model for group %s in %.2fs (best iteration: %d, anchor_col=%s)",
                key or "(all)",
                time.perf_counter() - g_t0,
                bundle.get_best_iteration(),
                bundle.anchor_col,
            )

        self.model = result
        logger.info("Finished Global Multi-Horizon XGBoost Mean training in %.2fs", time.perf_counter() - t0)
        return result

    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: XGBoostMeanModel | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        t0 = time.perf_counter()
        xgb_container = model if model is not None else self.model
        if xgb_container is None:
            raise ValueError("XGBoostMeanForecaster has not been fitted yet.")

        test_data, target_cols, _, _ = self._resolve_inference_inputs(
            ts=ts,
            df=df,
            period=period,
            fallback_target_cols=xgb_container.target_cols,
            fallback_feature_cols=xgb_container.feature_cols,
        )
        for tier_col in ("velocity_tier", "demand_regime"):
            if tier_col in xgb_container.train_groups and tier_col not in test_data.columns:
                test_data[tier_col] = 2 if tier_col == "demand_regime" else 0

        logger.info(
            "Generating XGBoost Mean predictions for %d rows across %d horizons...",
            len(test_data),
            len(xgb_container.target_cols),
        )
        preds_mu = {target: np.full(len(test_data), np.nan) for target in xgb_container.target_cols}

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
                if group_models is None:
                    logger.warning("No XGBoost Mean model available for group %s; skipping %d rows", key, len(idx))
                    continue

                group_df = test_data.iloc[idx]
                stack_spec = xgb_container.stack_spec
                assert stack_spec is not None
                bundle = group_models[GLOBAL_MODEL_KEY]
                m_rows = len(group_df)
                full_idx = np.arange(m_rows, dtype=np.intp)
                X_stacked, _, _ = build_stacked_horizon_frame(
                    group_df,
                    stack_spec,
                    [full_idx] * len(stack_spec.target_cols),
                    include_targets=False,
                )
                stacked_mu = predict_xgboost_mean(
                    bundle, X_stacked, stack_spec.stacked_num_cols, stack_spec.stacked_cat_cols
                )
                del X_stacked
                for h_i, target in enumerate(stack_spec.target_cols):
                    preds_mu[target][idx] = stacked_mu[h_i * m_rows : (h_i + 1) * m_rows]

        schema = ForecastSchema(
            target_cols=xgb_container.target_cols,
            representation=ForecastRepresentation.POINT,
            forecaster_type=self.forecaster_type,
        )
        new_cols = {schema.mean_col(target): arr for target, arr in preds_mu.items()}
        test_data = pd.concat([test_data, pd.DataFrame(new_cols, index=test_data.index)], axis=1)
        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(xgb_container.target_cols))
        schema.attach(test_data)
        logger.info("XGBoost Mean predictions completed in %.2fs", time.perf_counter() - t0)
        return test_data

    def save(self, out_dir: Path | str, prefix: str = "xgboost_mean") -> Path:
        if self.model is None:
            raise ValueError("XGBoostMeanForecaster has not been fitted yet.")
        out_path = Path(out_dir)
        self._save_base_context(
            out_path,
            extra_meta={
                "objective": self.objective,
                "train_groups": self.train_groups,
                "extra_cat_cols": list(self.extra_cat_cols),
                "num_valid_periods": self.num_valid_periods,
                "num_valid_days": self.num_valid_periods,
                "max_train_periods": self.max_train_periods,
                "max_train_days": self.max_train_periods,
                "xgboost_params": self.xgboost_params,
                "restrict_future_leads": self.restrict_future_leads,
                "velocity_tiers": self.velocity_tiers,
                "horizon_subsample_frac": self.horizon_subsample_frac,
                "stacked_zero_subsample_frac": self.stacked_zero_subsample_frac,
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
        prefix: str = "xgboost_mean",
        device: str | None = "auto",
    ) -> "XGBoostMeanForecaster":
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        saved_prefix = meta.get("prefix", prefix)
        xgb_model = XGBoostMeanModel.load(out_path, prefix=saved_prefix, device=device)
        forecaster = cls(
            objective=str(meta.get("objective", xgb_model.objective)),
            train_groups=meta.get("train_groups", list(xgb_model.train_groups)),
            extra_cat_cols=tuple(meta.get("extra_cat_cols", ("item_id", "dept_id", "cat_id"))),
            num_valid_periods=int(meta.get("num_valid_periods", meta.get("num_valid_days", 28))),
            max_train_periods=meta.get("max_train_periods", meta.get("max_train_days")),
            xgboost_params=meta.get("xgboost_params"),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            velocity_tiers=meta.get("velocity_tiers", False),
            horizon_subsample_frac=float(meta.get("horizon_subsample_frac", 1.0)),
            stacked_zero_subsample_frac=float(meta.get("stacked_zero_subsample_frac", 0.25)),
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
