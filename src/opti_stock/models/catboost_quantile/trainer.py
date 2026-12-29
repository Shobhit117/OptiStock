"""CatBoost quantile training, GPU quantile ensemble, inference, and `CatBoostQuantileModel`."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from opti_stock.distributions.quantile import (
    DEFAULT_QUANTILES,
    rearrange_quantiles,
    validate_quantile_levels,
)
from opti_stock.models.contracts import quantile_col_name
from opti_stock.models.catboost_quantile.stacking import (
    DEFAULT_CATBOOST_PARAMS,
    GLOBAL_MODEL_KEY,
    HorizonStackSpec,
    build_stacked_horizon_frame,
    multiquantile_loss,
    prepare_features,
    stacked_fit_valid_indices,
)

logger = logging.getLogger(__name__)


@dataclass
class GPUQuantileEnsemble:
    """
    GPU-accelerated multi-quantile wrapper over ``K`` single-quantile ``CatBoostRegressor``
    models trained with ``loss_function="Quantile:alpha=<q>"`` on a shared quantized ``Pool``.

    Why this exists
    ---------------
    CatBoost's CUDA backend does not implement ``MultiQuantile`` on GPU (raising
    ``CatBoostError: optimization scheme is not supported for GPU learning Loss=MultiQuantile``),
    whereas single-quantile ``Quantile:alpha=<q>`` is natively CUDA-accelerated and reuses the
    quantized feature/CTR histograms cached on ``train_pool`` and ``eval_pool`` across all ``K``
    quantile fits—yielding a ~10x-15x training speedup on large multi-million-row panels while
    providing dedicated tree splits per quantile level.
    """

    quantiles: tuple[float, ...]
    models: list[Any]

    @property
    def feature_names_(self) -> list[str]:
        return list(self.models[0].feature_names_) if self.models else []

    def predict(self, data: Any) -> np.ndarray:
        cols = [np.asarray(m.predict(data), dtype=float).ravel() for m in self.models]
        return np.column_stack(cols) if cols else np.empty((0, 0), dtype=float)

    def get_best_iteration(self) -> int:
        iters = [int(it) for m in self.models if (it := m.get_best_iteration()) is not None]
        return int(round(float(np.mean(iters)))) if iters else 0

    def get_feature_importance(self) -> np.ndarray:
        if not self.models:
            return np.empty(0, dtype=float)
        return np.mean([ np.asarray(m.get_feature_importance(), dtype=float) for m in self.models ], axis=0)

def _is_gpu_task(model_params: dict[str, Any]) -> bool:
    return str(model_params.get("task_type", "CPU")).strip().upper() == "GPU"

def _fit_gpu_quantile_ensemble(
    train_pool: Any,
    eval_pool: Any | None,
    quantiles: list[float] | tuple[float, ...],
    model_params: dict[str, Any],
) -> GPUQuantileEnsemble:
    from catboost import CatBoostRegressor

    levels = validate_quantile_levels(quantiles)
    gpu_base = {k: v for k, v in model_params.items() if k not in ("loss_function", "eval_metric")}
    # Enforce Plain boosting + Exact weighted leaf quantiles by default on GPU: otherwise CatBoost GPU
    # falls back to Ordered boosting + 1-step Gradient leaf updates on medium panels, which severely
    # distorts extreme quantiles (e.g. q=0.99) and caps high-velocity leaf values. Also default
    # max_ctr_complexity=1 to avoid redundant multi-way online CTR combinations across K quantile fits.
    gpu_base.setdefault("boosting_type", "Plain")
    gpu_base.setdefault("leaf_estimation_method", "Exact")
    gpu_base.setdefault("max_ctr_complexity", 1)
    # Suppress repetitive per-tree console spam across 13 quantiles while keeping training fast:
    gpu_base["verbose"] = 0
    fitted: list[Any] = []
    for q in levels:
        q_params = {**gpu_base, "loss_function": f"Quantile:alpha={q:g}"}
        m = CatBoostRegressor(**q_params)
        m.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
        fitted.append(m)
    return GPUQuantileEnsemble(quantiles=levels, models=fitted)

def train_catboost_quantile_stacked(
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
):
    """
    Fit a single global multi-horizon ``CatBoostRegressor`` with ``MultiQuantile`` loss (CPU)
    or a shared-Pool :class:`GPUQuantileEnsemble` (when ``task_type="GPU"``) on a pre-stacked
    ``(X_train, y_train)`` panel and optional temporal validation set ``(X_eval, y_eval)``.
    """
    from catboost import CatBoostRegressor, Pool

    model_params = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    has_eval = X_eval is not None and y_eval is not None and len(X_eval) > 0
    if not has_eval:
        model_params.pop("early_stopping_rounds", None)

    is_gpu = _is_gpu_task(model_params)
    y_tr_lbl = y_train
    y_ev_lbl = y_eval
    if is_gpu:
        # Break massive zero-target tie blocks (e.g. >3M zeros at q=0.05) that trigger an out-of-bounds
        # segmented radix-sort access (CUDA error 700) inside CatBoost's GPU Exact leaf estimator.
        rng_tb = np.random.default_rng(int(model_params.get("random_seed", 42)))
        y_tr_lbl = np.asarray(y_train, dtype=np.float32) + rng_tb.uniform(0.0, 1e-4, size=len(y_train)).astype(np.float32)
        if has_eval and y_eval is not None:
            y_ev_lbl = np.asarray(y_eval, dtype=np.float32) + rng_tb.uniform(0.0, 1e-4, size=len(y_eval)).astype(np.float32)

    train_pool = Pool(
        prepare_features(X_train, feature_cols, cat_feature_cols),
        label=y_tr_lbl,
        cat_features=cat_feature_cols,
        weight=w_train,
    )
    eval_pool = None
    if has_eval:
        eval_pool = Pool(
            prepare_features(X_eval, feature_cols, cat_feature_cols),
            label=y_ev_lbl,
            cat_features=cat_feature_cols,
            weight=w_eval,
        )

    if is_gpu:
        return _fit_gpu_quantile_ensemble(train_pool, eval_pool, quantiles, model_params)

    model_params["loss_function"] = multiquantile_loss(quantiles)
    model = CatBoostRegressor(**model_params)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
    return model

def train_catboost_quantile(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    cat_feature_cols: list[str],
    target_col: str,
    quantiles: list[float] | tuple[float, ...],
    eval_df: pd.DataFrame | None = None,
    params: dict[str, Any] | None = None,
    weight_col: str | None = "sample_weight",
):
    """
    Fit a ``CatBoostRegressor`` with ``MultiQuantile`` loss (CPU) or :class:`GPUQuantileEnsemble`
    (GPU) for a single target column ``target_col``.
    """
    from catboost import CatBoostRegressor, Pool

    model_params = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    if eval_df is None or eval_df.empty:
        model_params.pop("early_stopping_rounds", None)

    train_weights = (
        train_df[weight_col].to_numpy(dtype=float)
        if (weight_col is not None and weight_col in train_df.columns)
        else None
    )
    is_gpu = _is_gpu_task(model_params)
    y_tr_arr = train_df[target_col].to_numpy(dtype=np.float32 if is_gpu else float)
    if is_gpu:
        rng_tb = np.random.default_rng(int(model_params.get("random_seed", 42)))
        y_tr_arr = y_tr_arr + rng_tb.uniform(0.0, 1e-4, size=len(y_tr_arr)).astype(np.float32)

    train_pool = Pool(
        prepare_features(train_df, feature_cols, cat_feature_cols),
        label=y_tr_arr,
        cat_features=cat_feature_cols,
        weight=train_weights,
    )
    eval_pool = None
    if eval_df is not None and not eval_df.empty:
        eval_weights = (
            eval_df[weight_col].to_numpy(dtype=float)
            if (weight_col is not None and weight_col in eval_df.columns)
            else None
        )
        y_ev_arr = eval_df[target_col].to_numpy(dtype=np.float32 if is_gpu else float)
        if is_gpu:
            y_ev_arr = y_ev_arr + rng_tb.uniform(0.0, 1e-4, size=len(y_ev_arr)).astype(np.float32)
        eval_pool = Pool(
            prepare_features(eval_df, feature_cols, cat_feature_cols),
            label=y_ev_arr,
            cat_features=cat_feature_cols,
            weight=eval_weights,
        )

    if is_gpu:
        return _fit_gpu_quantile_ensemble(train_pool, eval_pool, quantiles, model_params)

    model_params["loss_function"] = multiquantile_loss(quantiles)
    model = CatBoostRegressor(**model_params)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
    return model

def predict_catboost_quantile(
    model, df: pd.DataFrame, feature_cols: list[str], cat_feature_cols: list[str]
) -> np.ndarray:
    """
    Predict all quantiles for ``df`` using a fitted ``CatBoostRegressor`` and apply
    :func:`rearrange_quantiles` so the returned ``(n_obs, n_quantiles)`` matrix is guaranteed
    monotonically non-decreasing and non-negative.
    """
    from catboost import Pool

    if len(df) == 0:
        return np.empty((0, 0), dtype=float)
    pool = Pool(prepare_features(df, feature_cols, cat_feature_cols), cat_features=cat_feature_cols)
    pred = np.asarray(model.predict(pool), dtype=float)
    return rearrange_quantiles(np.atleast_2d(pred).reshape(len(df), -1))

@dataclass
class CatBoostQuantileModel:
    """
    Serializable container holding the fitted global multi-horizon ``CatBoostRegressor``
    (one model per partition group under key ``GLOBAL_MODEL_KEY = "__global__"``) and its
    :class:`HorizonStackSpec` metadata.
    """

    quantiles: tuple[float, ...]
    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    train_groups: list[str] = field(default_factory=list)
    models: dict[tuple, dict[str, Any]] = field(default_factory=dict)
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

    def feature_importance(self) -> pd.DataFrame:
        """Return a tidy DataFrame of CatBoost feature importances across all groups."""
        rows = []
        for group_key, group_models in self.models.items():
            for target, model in group_models.items():
                label = "all_horizons" if target == GLOBAL_MODEL_KEY else target
                for feat, imp in zip(model.feature_names_, model.get_feature_importance()):
                    rows.append(
                        {
                            **dict(zip(self.train_groups, group_key)),
                            "target": label,
                            "feature": feat,
                            "importance": imp,
                        }
                    )
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "catboost") -> None:
        """Save all ``CatBoostRegressor`` models as ``.cbm`` files plus ``<prefix>_meta.json`` in ``out_dir``."""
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
            for target, model in group_models.items():
                suffix = "global" if target == GLOBAL_MODEL_KEY else target
                if isinstance(model, GPUQuantileEnsemble):
                    file_names: list[str] = []
                    for q, q_model in zip(model.quantiles, model.models):
                        q_file = f"{prefix}_{group_str}_{suffix}_q{q:g}.cbm"
                        q_model.save_model(str(out_dir / q_file))
                        file_names.append(q_file)
                    meta["models"].append(
                        {
                            "group_key": [str(k) for k in group_key],
                            "target": target,
                            "files": file_names,
                            "ensemble_quantiles": [float(q) for q in model.quantiles],
                            "best_iteration": model.get_best_iteration(),
                        }
                    )
                else:
                    file_name = f"{prefix}_{group_str}_{suffix}.cbm"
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
    def load(cls, out_dir: Path | str, prefix: str = "catboost") -> "CatBoostQuantileModel":
        """Reconstruct a :class:`CatBoostQuantileModel` from ``<prefix>_meta.json`` and ``.cbm`` files in ``out_dir``."""
        from catboost import CatBoostRegressor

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
        for entry in meta["models"]:
            if "files" in entry:
                sub_models = []
                for q_file in entry["files"]:
                    q_m = CatBoostRegressor()
                    q_m.load_model(str(out_dir / q_file))
                    sub_models.append(q_m)
                q_levels = tuple(float(q) for q in entry.get("ensemble_quantiles", meta["quantiles"]))
                model: Any = GPUQuantileEnsemble(quantiles=q_levels, models=sub_models)
            else:
                model = CatBoostRegressor()
                model.load_model(str(out_dir / entry["file"]))
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["target"]] = model
        return obj
