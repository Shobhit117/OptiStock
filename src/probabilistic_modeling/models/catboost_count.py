"""
Parametric count GBT forecasters on CatBoost (`models/catboost_count.py`).

What this module provides
-------------------------
:class:`CatBoostCountForecaster` turns a single global multi-horizon CatBoost model (the same
target-day-aligned stacked panel used by :class:`CatBoostQuantileForecaster`) into an exact
discrete predictive distribution:

- ``distribution="poisson"``: ``Y ~ Poisson(mu(x, h))`` with ``mu`` from a CatBoost ``Poisson`` model.
- ``distribution="nbinom"``: ``Y ~ NB2(mu(x, h), alpha)`` where ``mu`` comes from the same CatBoost
  ``Poisson`` model (the Poisson deviance is a proper scoring rule for the conditional mean, so
  ``mu`` stays consistent under over-dispersion) and the dispersion ``alpha`` is estimated by 1-D
  maximum likelihood **on the held-out validation window** per ``(demand regime, horizon bucket)``.
- ``hurdle=True``: two stacked CatBoost models
  1. zero stage ``pi(x, h) = P(Y > 0)`` (``Logloss`` on all rows), and
  2. positive stage ``m(x, h) = E[Y | Y > 0]`` (``Poisson`` loss on positive rows only),
  combined with a zero-truncated Poisson / NB2 positive part whose untruncated rate ``lambda`` is
  recovered from ``m`` by solving ``lambda / (1 - p0(lambda, alpha)) = m``.

Why the dispersion is estimated on validation data
--------------------------------------------------
In-sample GBT means are overfit, so in-sample residuals are too small and an in-sample ``alpha``
would be biased towards zero (over-confident, too-narrow predictive intervals). Fitting ``alpha``
on the temporally held-out ``num_valid_days`` window with ``mu`` fixed gives honest dispersion.
``alpha`` is horizon-bucketed because uncertainty about ``mu`` grows with lead time.

Output contract
---------------
Predictions use exactly the GLM column schema (``<target>_mu``, ``<target>_alpha`` and, for hurdle
models, ``<target>_pi`` and ``<target>_lambda``), so :meth:`DDLTCalculator.from_glm_group`,
:func:`populate_model_quantiles` and :func:`evaluate_forecast_pit` reuse their exact Numba
Poisson / NB2 / hurdle kernels without modification. ``alpha = 0`` encodes Poisson.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from probabilistic_modeling.ddlt import DDLTCalculator
from probabilistic_modeling.distributions.discrete import DiscreteDistribution
from probabilistic_modeling.models.base import (
    ProbabilisticForecaster,
    _apply_ddlt_across_groups,
    register_forecaster,
)
from probabilistic_modeling.models.catboost_quantile import (
    DEFAULT_CATBOOST_PARAMS,
    HorizonStackSpec,
    build_stacked_horizon_frame,
    prepare_features,
    stacked_fit_valid_indices,
)
from probabilistic_modeling.models.contracts import ForecastRepresentation, ForecastSchema
from probabilistic_modeling.models.metrics import compute_forecasting_metrics

if TYPE_CHECKING:
    from probabilistic_modeling.time_series import DiscreteTimeSeries

logger = logging.getLogger(__name__)

_LOG_ALPHA_BOUNDS = (-9.0, 4.0)  # alpha in [1.2e-4, 54.6]
_ALL_KEY = "__all__"
_MIN_COND_MEAN = 1.0 + 1e-6


# ---------------------------------------------------------------------------
# Dispersion estimation helpers (vectorized NumPy / SciPy)
# ---------------------------------------------------------------------------


def _nb2_logpmf(y: np.ndarray, mu: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Elementwise NB2 log-PMF with mean ``mu`` and variance ``mu * (1 + alpha * mu)`` (Poisson when ``alpha <= 0``)."""
    mu = np.maximum(mu, 1e-12)
    alpha = np.asarray(alpha, dtype=np.float64)
    if np.all(alpha <= 0.0):
        return y * np.log(mu) - mu - gammaln(y + 1.0)
    a = np.maximum(alpha, 1e-12)
    r = 1.0 / a
    am = a * mu
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1.0) - r * np.log1p(am) + y * (np.log(am) - np.log1p(am))


def _log_pos_mass(lam: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """``log(1 - P(Y = 0))`` for Poisson(``lam``) (``alpha <= 0``) or NB2(``lam``, ``alpha``)."""
    alpha = np.asarray(alpha, dtype=np.float64)
    a_safe = np.where(alpha > 0.0, alpha, 1.0)
    log_p0 = np.where(alpha > 0.0, -np.log1p(a_safe * lam) / a_safe, -lam)
    return np.log(np.maximum(-np.expm1(log_p0), 1e-300))


def zt_lambda_from_conditional_mean(
    cond_mean: np.ndarray, alpha: float | np.ndarray, n_iter: int = 64
) -> np.ndarray:
    """
    Invert the zero-truncated mean map: find the untruncated rate ``lambda`` such that
    ``lambda / (1 - p0(lambda, alpha)) = cond_mean`` for every element (vectorized bisection in
    log space). ``cond_mean`` is clamped to ``> 1`` because a zero-truncated count has mean ``>= 1``.
    """
    m = np.maximum(np.asarray(cond_mean, dtype=np.float64), _MIN_COND_MEAN)
    alpha_arr = np.broadcast_to(np.asarray(alpha, dtype=np.float64), m.shape)
    lo = np.full(m.shape, -25.0)
    hi = np.log(m)  # lambda <= E[Y | Y > 0]
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        lam = np.exp(mid)
        ratio = lam / np.exp(_log_pos_mass(lam, alpha_arr))
        too_big = ratio > m
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    return np.exp(0.5 * (lo + hi))


def fit_nb2_alpha(
    y: np.ndarray, mu: np.ndarray, weights: np.ndarray | None = None, min_rows: int = 50
) -> float | None:
    """
    Weighted 1-D maximum-likelihood estimate of the NB2 dispersion ``alpha`` with means ``mu`` held fixed.
    Returns ``None`` when fewer than ``min_rows`` valid observations are available.
    """
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(w) & (w > 0)
    if int(ok.sum()) < min_rows:
        return None
    y, mu, w = y[ok], np.maximum(mu[ok], 1e-12), w[ok]
    w_sum = float(w.sum())

    def _nll(log_a: float) -> float:
        return -float(np.dot(w, _nb2_logpmf(y, mu, np.exp(log_a)))) / w_sum

    res = minimize_scalar(_nll, bounds=_LOG_ALPHA_BOUNDS, method="bounded", options={"xatol": 1e-3})
    return float(np.exp(res.x))


def fit_ztnb2_alpha(
    y_pos: np.ndarray, cond_mean: np.ndarray, weights: np.ndarray | None = None, min_rows: int = 50
) -> float | None:
    """
    Weighted 1-D maximum-likelihood estimate of the zero-truncated NB2 dispersion ``alpha`` on
    positive observations ``y_pos >= 1`` given predicted conditional means ``E[Y | Y > 0]`` (for
    every candidate ``alpha`` the untruncated rate is re-derived via :func:`zt_lambda_from_conditional_mean`).
    """
    y = np.asarray(y_pos, dtype=np.float64)
    m = np.asarray(cond_mean, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(m) & (y >= 1.0) & np.isfinite(w) & (w > 0)
    if int(ok.sum()) < min_rows:
        return None
    y, m, w = y[ok], m[ok], w[ok]
    w_sum = float(w.sum())

    def _nll(log_a: float) -> float:
        a = float(np.exp(log_a))
        lam = zt_lambda_from_conditional_mean(m, a, n_iter=48)
        ll = _nb2_logpmf(y, lam, a) - _log_pos_mass(lam, a)
        return -float(np.dot(w, ll)) / w_sum

    res = minimize_scalar(_nll, bounds=_LOG_ALPHA_BOUNDS, method="bounded", options={"xatol": 2e-3})
    return float(np.exp(res.x))


def _regime_str(v: Any) -> str:
    """Canonical string key for a demand-regime value (``2``, ``2.0`` and ``'2'`` all map to ``'2'``)."""
    try:
        f = float(v)
        if np.isfinite(f) and f == int(f):
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(v)


def _group_key_str(key: tuple) -> str:
    return "|".join(str(k) for k in key) if key else _ALL_KEY


# ---------------------------------------------------------------------------
# Low-level CatBoost fitting
# ---------------------------------------------------------------------------


def _fit_catboost_stage(
    kind: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_va: pd.DataFrame | None,
    y_va: np.ndarray | None,
    w_va: np.ndarray | None,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None,
):
    """Fit a CatBoost ``Poisson`` regressor (``kind="poisson"``) or ``Logloss`` classifier (``kind="binary"``)."""
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    p = {**DEFAULT_CATBOOST_PARAMS, **(params or {})}
    p["loss_function"] = "Logloss" if kind == "binary" else "Poisson"
    p.pop("eval_metric", None)
    has_eval = X_va is not None and y_va is not None and len(X_va) > 0
    if has_eval and kind == "binary" and len(np.unique(y_va)) < 2:
        has_eval = False
    if not has_eval:
        p.pop("early_stopping_rounds", None)

    train_pool = Pool(prepare_features(X_tr, num_cols, cat_cols), label=y_tr, cat_features=cat_cols, weight=w_tr)
    eval_pool = (
        Pool(prepare_features(X_va, num_cols, cat_cols), label=y_va, cat_features=cat_cols, weight=w_va)
        if has_eval
        else None
    )
    model = CatBoostClassifier(**p) if kind == "binary" else CatBoostRegressor(**p)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
    return model


def _predict_stage(model, X: pd.DataFrame, num_cols: list[str], cat_cols: list[str], kind: str) -> np.ndarray:
    from catboost import Pool

    pool = Pool(prepare_features(X, num_cols, cat_cols), cat_features=cat_cols)
    if kind == "binary":
        return np.asarray(model.predict_proba(pool), dtype=np.float64)[:, 1]
    return np.asarray(model.predict(pool, prediction_type="Exponent"), dtype=np.float64)


# ---------------------------------------------------------------------------
# Serializable model container
# ---------------------------------------------------------------------------


@dataclass
class CatBoostCountModel:
    """
    Fitted container for :class:`CatBoostCountForecaster`.

    ``models[group_key]`` holds ``{"mean": CatBoostRegressor}`` (standard) or
    ``{"zero": CatBoostClassifier, "positive": CatBoostRegressor}`` (hurdle).
    ``alpha_table[group_key_str][regime_str]`` is a per-horizon list of dispersions (``0.0`` = Poisson),
    with ``"__all__"`` holding the regime-pooled fallback. ``constants[group_key_str]`` stores
    degenerate-stage fallbacks (e.g. ``{"pi": 1.0}`` when a group had no zero targets).
    """

    target_cols: list[str]
    feature_cols: list[str]
    cat_feature_cols: list[str]
    stack_spec: HorizonStackSpec
    distribution: str = "nbinom"
    hurdle: bool = False
    train_groups: list[str] = field(default_factory=list)
    alpha_group_col: str | None = "demand_regime"
    models: dict[tuple, dict[str, Any]] = field(default_factory=dict)
    alpha_table: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    constants: dict[str, dict[str, float]] = field(default_factory=dict)

    @staticmethod
    def group_key(values: Any) -> tuple[str, ...]:
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(str(v) for v in values)

    def feature_importance(self) -> pd.DataFrame:
        """Tidy feature importances for every fitted stage (``"mean"``, ``"zero"``, ``"positive"``)."""
        rows = []
        for key, stages in self.models.items():
            for stage, model in stages.items():
                for feat, imp in zip(model.feature_names_, model.get_feature_importance()):
                    rows.append({**dict(zip(self.train_groups, key)), "stage": stage, "feature": feat, "importance": imp})
        return pd.DataFrame(rows)

    def save(self, out_dir: Path | str, prefix: str = "catboost_count") -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "target_cols": self.target_cols,
            "feature_cols": self.feature_cols,
            "cat_feature_cols": self.cat_feature_cols,
            "stack_spec": self.stack_spec.to_dict(),
            "distribution": self.distribution,
            "hurdle": self.hurdle,
            "train_groups": self.train_groups,
            "alpha_group_col": self.alpha_group_col,
            "alpha_table": self.alpha_table,
            "constants": self.constants,
            "models": [],
        }
        for key, stages in self.models.items():
            gstr = "_".join(key) or "all"
            for stage, model in stages.items():
                fname = f"{prefix}_{gstr}_{stage}.cbm"
                model.save_model(str(out_dir / fname))
                meta["models"].append({"group_key": list(key), "stage": stage, "file": fname})
        (out_dir / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "catboost_count") -> "CatBoostCountModel":
        from catboost import CatBoostClassifier, CatBoostRegressor

        out_dir = Path(out_dir)
        meta = json.loads((out_dir / f"{prefix}_meta.json").read_text(encoding="utf-8"))
        obj = cls(
            target_cols=list(meta["target_cols"]),
            feature_cols=list(meta["feature_cols"]),
            cat_feature_cols=list(meta["cat_feature_cols"]),
            stack_spec=HorizonStackSpec.from_dict(meta["stack_spec"]),
            distribution=meta["distribution"],
            hurdle=bool(meta["hurdle"]),
            train_groups=list(meta["train_groups"]),
            alpha_group_col=meta.get("alpha_group_col"),
            alpha_table={g: {r: [float(a) for a in v] for r, v in d.items()} for g, d in meta["alpha_table"].items()},
            constants={g: {k: float(v) for k, v in d.items()} for g, d in meta.get("constants", {}).items()},
        )
        for entry in meta["models"]:
            model = CatBoostClassifier() if entry["stage"] == "zero" else CatBoostRegressor()
            model.load_model(str(out_dir / entry["file"]))
            obj.models.setdefault(tuple(entry["group_key"]), {})[entry["stage"]] = model
        return obj


# ---------------------------------------------------------------------------
# Forecaster
# ---------------------------------------------------------------------------


@register_forecaster("catboost_count")
class CatBoostCountForecaster(ProbabilisticForecaster):
    """
    Single global multi-horizon CatBoost forecaster with an exact parametric count distribution
    (Poisson, NB2, or zero-hurdle Poisson / NB2). See the module docstring for the model definition.

    Parameters
    ----------
    distribution : {"nbinom", "poisson"}
        Count family. ``"poisson"`` fixes ``alpha = 0``.
    hurdle : bool
        Use the two-stage zero-hurdle formulation (``pi`` + zero-truncated positive part).
    alpha_horizon_edges : tuple of int
        Left edges of the horizon buckets that receive separate dispersion estimates
        (default ``(0, 1, 4, 8)`` -> buckets ``{0}, {1..3}, {4..7}, {8..H-1}``).
    alpha_group_col : str or None
        Series-level column (default SBC ``"demand_regime"``) whose levels receive separate
        dispersions; buckets with fewer than ``min_alpha_rows`` validation rows fall back to the
        regime-pooled estimate.
    stacked_zero_subsample_frac, horizon_subsample_frac
        Same stacked-panel thinning controls as :class:`CatBoostQuantileForecaster`.
    """

    forecaster_type = "catboost_count"

    def __init__(
        self,
        distribution: str = "nbinom",
        hurdle: bool = False,
        train_groups: tuple[str, ...] | list[str] | None = None,
        extra_cat_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id"),
        num_valid_periods: int = 28,
        max_train_periods: int | None = None,
        catboost_params: dict[str, Any] | None = None,
        restrict_future_leads: bool = False,
        stacked_zero_subsample_frac: float = 0.25,
        horizon_subsample_frac: float = 1.0,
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
        self.train_groups = list(train_groups) if train_groups else []
        self.extra_cat_cols = tuple(extra_cat_cols)
        self.num_valid_periods = eff_valid
        self.num_valid_days = eff_valid
        self.max_train_periods = eff_max_train
        self.max_train_days = eff_max_train
        self.catboost_params = catboost_params
        self.restrict_future_leads = bool(restrict_future_leads)
        self.stacked_zero_subsample_frac = float(stacked_zero_subsample_frac)
        self.horizon_subsample_frac = float(horizon_subsample_frac)
        self.alpha_horizon_edges = tuple(edges)
        self.alpha_group_col = alpha_group_col
        self.min_alpha_rows = int(min_alpha_rows)
        self.model: CatBoostCountModel | None = None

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

    # ------------------------------------------------------------------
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
        """Dispersion per ``(regime, horizon bucket)`` with hierarchical fallback to the regime-pooled bucket and all data."""
        fit_fn = fit_ztnb2_alpha if zero_truncated else fit_nb2_alpha
        n_h = len(target_offsets)
        if self.distribution == "poisson":
            table = {_ALL_KEY: [0.0] * n_h}
            if regimes is not None:
                for r in np.unique(regimes):
                    table[str(r)] = [0.0] * n_h
            return table

        buckets = np.array([self._bucket_of(int(h)) for h in h_arr], dtype=np.int64) if len(h_arr) else np.empty(0, np.int64)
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

    def fit(self, ts: "DiscreteTimeSeries") -> CatBoostCountModel:
        """Fit the stacked CatBoost stage(s) per partition group and estimate validation-window dispersions."""
        t0 = time.perf_counter()
        self._bind_training_context(ts)
        partition_cols = list(self.train_groups)
        extra_cats = [c for c in self.extra_cat_cols if c in ts.df.columns and c not in partition_cols]
        cat_cols = list(dict.fromkeys(list(ts.categorical_feature_cols) + extra_cats))
        feature_cols = [c for c in ts.feature_cols if c not in cat_cols]
        self.feature_cols_ = list(feature_cols)
        self.cat_feature_cols_ = list(cat_cols)

        stack_spec = HorizonStackSpec.from_time_series(
            ts, feature_cols=feature_cols, cat_cols=cat_cols, restrict_future_leads=self.restrict_future_leads
        )
        s_num, s_cat = stack_spec.stacked_num_cols, stack_spec.stacked_cat_cols
        regime_col = self.alpha_group_col if (self.alpha_group_col and self.alpha_group_col in ts.df.columns) else None
        result = CatBoostCountModel(
            target_cols=list(ts.target_cols),
            feature_cols=feature_cols,
            cat_feature_cols=cat_cols,
            stack_spec=stack_spec,
            distribution=self.distribution,
            hurdle=self.hurdle,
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
        base_seed = int((self.catboost_params or {}).get("random_seed", 42))
        logger.info(
            "Starting CatBoost count training (distribution=%s, hurdle=%s, %d group(s), %d horizons)...",
            self.distribution,
            self.hurdle,
            len(groups),
            len(ts.target_cols),
        )

        for group_values, group_df in groups:
            g_t0 = time.perf_counter()
            key = CatBoostCountModel.group_key(group_values) if partition_cols else ()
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
            X_va, y_va, w_va = build_stacked_horizon_frame(group_df, stack_spec, val_idx, include_targets=True)
            has_val = len(X_va) > 0
            if not has_val:
                logger.warning("No validation pairs for group %s; dispersion will be estimated in-sample.", key or "(all)")
            if regime_col is not None:
                reg_vals = group_df[regime_col].map(_regime_str).to_numpy(dtype=object)
                reg_va = np.concatenate([reg_vals[i] for i in val_idx]) if has_val else None
                reg_tr = np.concatenate([reg_vals[i] for i in fit_idx])
            else:
                reg_va = reg_tr = None

            stages: dict[str, Any] = {}
            consts: dict[str, float] = {}
            if not self.hurdle:
                m_mean = _fit_catboost_stage(
                    "poisson", X_tr, y_tr, w_tr, X_va if has_val else None, y_va, w_va, s_num, s_cat, self.catboost_params
                )
                stages["mean"] = m_mean
                if has_val:
                    a_X, a_y, a_w, a_r = X_va, y_va, w_va, reg_va
                else:
                    a_X, a_y, a_w, a_r = X_tr, y_tr, w_tr, reg_tr
                a_pred = _predict_stage(m_mean, a_X, s_num, s_cat, "poisson")
                alpha_tab = self._estimate_alpha_table(
                    a_y, a_pred, a_w, a_X["horizon"].to_numpy(), a_r, stack_spec.target_offsets, zero_truncated=False
                )
            else:
                y_bin_tr = (y_tr > 0).astype(np.int64)
                if y_bin_tr.min() == y_bin_tr.max():
                    consts["pi"] = float(y_bin_tr[0]) if len(y_bin_tr) else 0.0
                else:
                    stages["zero"] = _fit_catboost_stage(
                        "binary",
                        X_tr,
                        y_bin_tr,
                        w_tr,
                        X_va if has_val else None,
                        (y_va > 0).astype(np.int64) if has_val else None,
                        w_va,
                        s_num,
                        s_cat,
                        self.catboost_params,
                    )
                pos_tr = y_tr > 0
                pos_va = (y_va > 0) if has_val else np.zeros(0, dtype=bool)
                if int(pos_tr.sum()) < 20:
                    consts["pos_mean"] = float(np.mean(y_tr[pos_tr])) if pos_tr.any() else 1.0
                    m_pos = None
                else:
                    m_pos = _fit_catboost_stage(
                        "poisson",
                        X_tr[pos_tr].reset_index(drop=True),
                        y_tr[pos_tr],
                        None if w_tr is None else w_tr[pos_tr],
                        X_va[pos_va].reset_index(drop=True) if pos_va.any() else None,
                        y_va[pos_va] if pos_va.any() else None,
                        None if (w_va is None or not pos_va.any()) else w_va[pos_va],
                        s_num,
                        s_cat,
                        self.catboost_params,
                    )
                    stages["positive"] = m_pos
                use_val = has_val and int(pos_va.sum()) >= 30
                if use_val:
                    a_X, a_y = X_va[pos_va].reset_index(drop=True), y_va[pos_va]
                    a_w = None if w_va is None else w_va[pos_va]
                    a_r = None if reg_va is None else reg_va[pos_va]
                else:
                    a_X, a_y = X_tr[pos_tr].reset_index(drop=True), y_tr[pos_tr]
                    a_w = None if w_tr is None else w_tr[pos_tr]
                    a_r = None if reg_tr is None else reg_tr[pos_tr]
                a_pred = (
                    _predict_stage(m_pos, a_X, s_num, s_cat, "poisson")
                    if m_pos is not None
                    else np.full(len(a_y), consts.get("pos_mean", 1.0))
                )
                alpha_tab = self._estimate_alpha_table(
                    a_y, a_pred, a_w, a_X["horizon"].to_numpy(), a_r, stack_spec.target_offsets, zero_truncated=True
                )

            result.models[key] = stages
            result.alpha_table[gkey] = alpha_tab
            if consts:
                result.constants[gkey] = consts
            logger.info(
                "Completed CatBoost count group %s in %.2fs (%d train / %d valid stacked rows; pooled alpha per horizon=%s)",
                key or "(all)",
                time.perf_counter() - g_t0,
                len(X_tr),
                len(X_va),
                np.round(alpha_tab[_ALL_KEY], 3).tolist(),
            )

        self.model = result
        logger.info("Finished CatBoost count training in %.2fs", time.perf_counter() - t0)
        return result

    # ------------------------------------------------------------------
    def predict(
        self,
        ts: "DiscreteTimeSeries | pd.DataFrame | None" = None,
        df: pd.DataFrame | None = None,
        model: CatBoostCountModel | None = None,
        period: Any = None,
    ) -> pd.DataFrame:
        """Generate ``<target>_mu`` / ``<target>_alpha`` (plus ``<target>_pi`` / ``<target>_lambda`` for hurdle models)."""
        t0 = time.perf_counter()
        cm = model if model is not None else self.model
        if cm is None:
            raise ValueError("CatBoostCountForecaster has not been fitted yet.")
        test_data, target_cols, _, _ = self._resolve_inference_inputs(
            ts=ts, df=df, period=period, fallback_target_cols=cm.target_cols, fallback_feature_cols=cm.feature_cols
        )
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
                key = cm.group_key(group_values) if cm.train_groups else ()
                gkey = _group_key_str(key)
                if key not in cm.models or gkey not in cm.alpha_table:
                    logger.warning("No CatBoost count model for group %s; skipping %d rows", key, len(idx))
                    continue
                stages = cm.models[key]
                consts = cm.constants.get(gkey, {})
                gdf = test_data.iloc[idx]
                m_rows = len(gdf)
                X, _, _ = build_stacked_horizon_frame(gdf, spec, [np.arange(m_rows, dtype=np.intp)] * n_h)

                # Per-row, per-horizon dispersion lookup (regime-specific with pooled fallback):
                tab = cm.alpha_table[gkey]
                a_mat = np.tile(np.asarray(tab[_ALL_KEY], dtype=np.float64), (m_rows, 1))
                if cm.alpha_group_col is not None and cm.alpha_group_col in gdf.columns:
                    regs = gdf[cm.alpha_group_col].map(_regime_str).to_numpy(dtype=object)
                    for r in pd.unique(regs):
                        if str(r) in tab:
                            a_mat[regs == r] = np.asarray(tab[str(r)], dtype=np.float64)
                a_flat = a_mat.T.reshape(-1)  # stacked order: horizon-major blocks of m_rows

                if not cm.hurdle:
                    mu_flat = _predict_stage(stages["mean"], X, s_num, s_cat, "poisson")
                    mu[idx] = mu_flat.reshape(n_h, m_rows).T
                else:
                    pi_flat = (
                        _predict_stage(stages["zero"], X, s_num, s_cat, "binary")
                        if "zero" in stages
                        else np.full(len(X), consts.get("pi", 0.0))
                    )
                    m_flat = (
                        _predict_stage(stages["positive"], X, s_num, s_cat, "poisson")
                        if "positive" in stages
                        else np.full(len(X), consts.get("pos_mean", 1.0))
                    )
                    m_flat = np.maximum(m_flat, _MIN_COND_MEAN)
                    lam_flat = zt_lambda_from_conditional_mean(m_flat, a_flat)
                    pi_flat = np.clip(pi_flat, 0.0, 1.0)
                    pi[idx] = pi_flat.reshape(n_h, m_rows).T
                    lam[idx] = lam_flat.reshape(n_h, m_rows).T
                    mu[idx] = (pi_flat * m_flat).reshape(n_h, m_rows).T
                alpha[idx] = a_mat

        schema = self.forecast_schema(target_cols=spec.target_cols, hurdle=cm.hurdle)
        new_cols: dict[str, np.ndarray] = {}
        for h_i, t in enumerate(spec.target_cols):
            if cm.hurdle:
                new_cols[schema.pi_col(t)] = pi[:, h_i]
                new_cols[schema.lambda_col(t)] = lam[:, h_i]
            new_cols[schema.mean_col(t)] = mu[:, h_i]
            new_cols[schema.alpha_col(t)] = alpha[:, h_i]
        test_data = pd.concat(
            [test_data.drop(columns=[c for c in new_cols if c in test_data.columns]), pd.DataFrame(new_cols, index=test_data.index)],
            axis=1,
        )
        compute_forecasting_metrics(test_data, target_cols, schema.mean_cols(spec.target_cols))
        schema.attach(test_data)
        logger.info("CatBoost count predictions for %d rows completed in %.2fs", n, time.perf_counter() - t0)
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
        model: CatBoostCountModel | None = None,
        period: Any = None,
        max_service_level: float | None = None,
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """Predict and convolve exact Poisson / NB2 / hurdle per-period PMFs over the lead time via `DDLTCalculator.from_glm_group`."""
        if lead_time is None:
            raise ValueError("'lead_time' distribution must be provided.")
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        cm = model if model is not None else self.model
        if cm is None:
            raise ValueError("CatBoostCountForecaster has not been fitted yet.")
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
            ),
        )

    # ------------------------------------------------------------------
    def save(self, out_dir: Path | str, prefix: str = "catboost_count") -> Path:
        if self.model is None:
            raise ValueError("CatBoostCountForecaster has not been fitted yet.")
        out_path = Path(out_dir)
        self._save_base_context(
            out_path,
            extra_meta={
                "distribution": self.distribution,
                "hurdle": self.hurdle,
                "train_groups": self.train_groups,
                "extra_cat_cols": list(self.extra_cat_cols),
                "num_valid_periods": self.num_valid_periods,
                "num_valid_days": self.num_valid_periods,
                "max_train_periods": self.max_train_periods,
                "max_train_days": self.max_train_periods,
                "catboost_params": self.catboost_params,
                "restrict_future_leads": self.restrict_future_leads,
                "stacked_zero_subsample_frac": self.stacked_zero_subsample_frac,
                "horizon_subsample_frac": self.horizon_subsample_frac,
                "alpha_horizon_edges": list(self.alpha_horizon_edges),
                "alpha_group_col": self.alpha_group_col,
                "min_alpha_rows": self.min_alpha_rows,
                "prefix": prefix,
            },
        )
        self.model.save(out_path, prefix=prefix)
        return out_path

    @classmethod
    def load(cls, out_dir: Path | str, prefix: str = "catboost_count") -> "CatBoostCountForecaster":
        out_path = Path(out_dir)
        meta_file = out_path / "forecaster_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        cm = CatBoostCountModel.load(out_path, prefix=meta.get("prefix", prefix))
        forecaster = cls(
            distribution=meta.get("distribution", cm.distribution),
            hurdle=bool(meta.get("hurdle", cm.hurdle)),
            train_groups=meta.get("train_groups", cm.train_groups),
            extra_cat_cols=tuple(meta.get("extra_cat_cols", ("item_id", "dept_id", "cat_id"))),
            num_valid_periods=int(meta.get("num_valid_periods", meta.get("num_valid_days", 28))),
            max_train_periods=meta.get("max_train_periods", meta.get("max_train_days")),
            catboost_params=meta.get("catboost_params"),
            restrict_future_leads=bool(meta.get("restrict_future_leads", False)),
            stacked_zero_subsample_frac=float(meta.get("stacked_zero_subsample_frac", 0.25)),
            horizon_subsample_frac=float(meta.get("horizon_subsample_frac", 1.0)),
            alpha_horizon_edges=tuple(meta.get("alpha_horizon_edges", (0, 1, 4, 8))),
            alpha_group_col=meta.get("alpha_group_col", cm.alpha_group_col),
            min_alpha_rows=int(meta.get("min_alpha_rows", 200)),
        )
        forecaster.model = cm
        if meta:
            forecaster._load_base_context(out_path, meta)
        else:
            forecaster.target_cols_ = list(cm.target_cols)
            forecaster.feature_cols_ = list(cm.feature_cols)
            forecaster.cat_feature_cols_ = list(cm.cat_feature_cols)
        return forecaster
