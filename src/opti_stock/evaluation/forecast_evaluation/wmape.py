"""Unified model quantile population and multi-quantile WMAPE / pinball evaluation."""
from __future__ import annotations

from typing import Sequence
import warnings

import numpy as np
import pandas as pd
from numba import njit, prange

from opti_stock.ddlt import (
    DEFAULT_SUPPORT_TOL,
    _count_pmf_truncated_numba,
    _hurdle_count_pmf_truncated_numba,
    _pmf_quantiles_numba,
)
from opti_stock.distributions.quantile import (
    DEFAULT_QUANTILES,
    validate_quantile_levels,
)
from opti_stock.models.contracts import (
    ForecastRepresentation,
    ForecastSchema,
    quantile_col_name,
)


@njit(parallel=True, cache=True)
def _glm_quantiles_batch_numba(
    mu_mat: np.ndarray,
    alpha_mat: np.ndarray,
    quantiles: np.ndarray,
    tol: float,
) -> np.ndarray:
    """
    Compute exact discrete quantiles ``F^{-1}(q)`` for ``(n_rows, n_horizons)`` Poisson / NB2
    predictions in parallel.

    Returns an array of shape ``(n_rows, n_horizons, n_quantiles)``.
    """
    n_rows, n_horizons = mu_mat.shape
    n_q = len(quantiles)
    out = np.full((n_rows, n_horizons, n_q), np.nan, dtype=np.float64)
    for i in prange(n_rows):
        for h in range(n_horizons):
            mu = mu_mat[i, h]
            if np.isnan(mu):
                continue
            if mu <= 0.0:
                for k in range(n_q):
                    out[i, h, k] = 0.0
                continue
            alpha = alpha_mat[i, h]
            pmf = _count_pmf_truncated_numba(mu, alpha, tol)
            out[i, h, :] = _pmf_quantiles_numba(pmf, 0, 1, quantiles)
    return out

@njit(parallel=True, cache=True)
def _hurdle_glm_quantiles_batch_numba(
    pi_mat: np.ndarray,
    lam_mat: np.ndarray,
    alpha_mat: np.ndarray,
    quantiles: np.ndarray,
    tol: float,
) -> np.ndarray:
    """
    Compute exact discrete quantiles ``F^{-1}(q)`` for ``(n_rows, n_horizons)`` Zero-Hurdle
    Poisson / NB2 predictions in parallel.

    Returns an array of shape ``(n_rows, n_horizons, n_quantiles)``.
    """
    n_rows, n_horizons = pi_mat.shape
    n_q = len(quantiles)
    out = np.full((n_rows, n_horizons, n_q), np.nan, dtype=np.float64)
    for i in prange(n_rows):
        for h in range(n_horizons):
            pi = pi_mat[i, h]
            lam = lam_mat[i, h]
            if np.isnan(pi) or np.isnan(lam):
                continue
            if pi <= 0.0 or lam <= 0.0:
                for k in range(n_q):
                    out[i, h, k] = 0.0
                continue
            alpha = alpha_mat[i, h]
            pmf = _hurdle_count_pmf_truncated_numba(pi, lam, alpha, tol)
            out[i, h, :] = _pmf_quantiles_numba(pmf, 0, 1, quantiles)
    return out

def populate_model_quantiles(
    pred_df: pd.DataFrame,
    target_cols: Sequence[str],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    tol: float = DEFAULT_SUPPORT_TOL,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Ensure that ``pred_df`` contains ``<target>_q<level>`` columns for every ``target`` in
    ``target_cols`` and every ``level`` in ``quantiles``.

    What it does
    ------------
    - If ``pred_df`` already has all ``<target>_q<level>`` columns (as produced by
      :class:`CatBoostQuantileForecaster` and :class:`EmpiricalQuantileForecaster`), returns
      ``pred_df`` unchanged (or a copy when ``inplace=False``).
    - If ``pred_df`` comes from :class:`GLMForecaster` (``hurdle=True`` with ``<target>_pi``
      and ``<target>_lambda``, or ``hurdle=False`` with ``<target>_mu`` and ``<target>_alpha``),
      evaluates the exact discrete predictive PMFs in parallel via Numba and populates all
      ``<target>_q<level>`` columns.
    """
    q_arr = validate_quantile_levels(quantiles)
    target_list = list(target_cols)
    out = pred_df if inplace else pred_df.copy()

    expected_cols = [quantile_col_name(t, float(q)) for t in target_list for q in q_arr]
    if all(col in out.columns for col in expected_cols):
        return out

    n_rows = len(out)
    n_horizons = len(target_list)
    if n_rows == 0 or n_horizons == 0:
        for col in expected_cols:
            if col not in out.columns:
                out[col] = np.nan
        return out

    schema = ForecastSchema.from_dataframe(out, target_cols=target_list, quantiles=q_arr)
    is_hurdle = schema.is_hurdle or all(
        f"{t}_pi" in out.columns and f"{t}_lambda" in out.columns for t in target_list
    )
    alpha_mat = np.column_stack(
        [
            out[f"{t}_alpha"].to_numpy(dtype=np.float64)
            if f"{t}_alpha" in out.columns
            else np.full(n_rows, np.nan, dtype=np.float64)
            for t in target_list
        ]
    )

    if is_hurdle:
        pi_mat = np.column_stack([out[f"{t}_pi"].to_numpy(dtype=np.float64) for t in target_list])
        lam_mat = np.column_stack([out[f"{t}_lambda"].to_numpy(dtype=np.float64) for t in target_list])
        q_tensor = _hurdle_glm_quantiles_batch_numba(
            np.ascontiguousarray(pi_mat),
            np.ascontiguousarray(lam_mat),
            np.ascontiguousarray(alpha_mat),
            np.ascontiguousarray(q_arr, dtype=np.float64),
            float(tol),
        )
    else:
        missing_mu = [t for t in target_list if f"{t}_mu" not in out.columns]
        if missing_mu:
            raise ValueError(
                f"Cannot populate quantiles: predictions are missing both quantile columns and "
                f"'<target>_mu' columns for {missing_mu}."
            )
        mu_mat = np.column_stack([out[f"{t}_mu"].to_numpy(dtype=np.float64) for t in target_list])
        q_tensor = _glm_quantiles_batch_numba(
            np.ascontiguousarray(mu_mat),
            np.ascontiguousarray(alpha_mat),
            np.ascontiguousarray(q_arr, dtype=np.float64),
            float(tol),
        )

    new_cols: dict[str, np.ndarray] = {}
    for h, t in enumerate(target_list):
        for k, q in enumerate(q_arr):
            col = quantile_col_name(t, float(q))
            if col not in out.columns:
                new_cols[col] = q_tensor[:, h, k]

    if new_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            for col, vals in new_cols.items():
                out[col] = vals
    return out

def _compute_quantile_wmape_row(
    y: np.ndarray,
    q_hat: np.ndarray,
    q_level: float | None,
    quantile_label: str,
) -> dict[str, float | int | str]:
    """Compute WMAPE, under/over WMAPE, pinball loss, and coverage on valid `(y, q_hat)` pairs."""
    valid = np.isfinite(y) & np.isfinite(q_hat)
    n_obs = int(valid.sum())
    if n_obs == 0:
        return {
            "quantile": quantile_label,
            "quantile_level": float(q_level) if q_level is not None else np.nan,
            "n_obs": 0,
            "actual": 0.0,
            "pred": 0.0,
            "under_diff": 0.0,
            "over_diff": 0.0,
            "abs_diff": 0.0,
            "wmape": np.nan,
            "under_wmape": np.nan,
            "over_wmape": np.nan,
            "pinball_loss": np.nan,
            "pinball_wmape": np.nan,
            "coverage": np.nan,
        }

    yv = y[valid]
    qv = q_hat[valid]
    actual = float(yv.sum())
    pred = float(qv.sum())
    diff = yv - qv
    under_diff = float(np.maximum(diff, 0.0).sum())
    over_diff = float(np.maximum(-diff, 0.0).sum())
    abs_diff = under_diff + over_diff

    if actual > 0.0:
        wmape = 100.0 * abs_diff / actual
        under_wmape = 100.0 * under_diff / actual
        over_wmape = 100.0 * over_diff / actual
    else:
        wmape = np.nan
        under_wmape = np.nan
        over_wmape = np.nan

    if q_level is not None and np.isfinite(q_level):
        tau = float(q_level)
        pinball_sum = tau * under_diff + (1.0 - tau) * over_diff
        pinball_loss = pinball_sum / n_obs
        pinball_wmape = (100.0 * 2.0 * pinball_sum / actual) if actual > 0.0 else np.nan
    else:
        pinball_loss = abs_diff / (2.0 * n_obs)
        pinball_wmape = wmape

    coverage = float(np.mean(yv <= qv))
    return {
        "quantile": quantile_label,
        "quantile_level": float(q_level) if q_level is not None else np.nan,
        "n_obs": n_obs,
        "actual": actual,
        "pred": pred,
        "under_diff": under_diff,
        "over_diff": over_diff,
        "abs_diff": abs_diff,
        "wmape": wmape,
        "under_wmape": under_wmape,
        "over_wmape": over_wmape,
        "pinball_loss": pinball_loss,
        "pinball_wmape": pinball_wmape,
        "coverage": coverage,
    }

def evaluate_quantile_wmape(
    pred_df: pd.DataFrame,
    target_cols: Sequence[str],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    group_cols: Sequence[str] | None = None,
    include_mean: bool = True,
    include_horizon_sum: bool = True,
    tol: float = DEFAULT_SUPPORT_TOL,
) -> pd.DataFrame:
    """
    Evaluate WMAPE, under/over WMAPE, pinball loss, and empirical coverage across all
    quantiles ``q in quantiles`` (and optionally ``"mean"`` from ``<target>_mu``).

    What it does
    ------------
    1. Automatically populates ``<target>_q<level>`` columns via :func:`populate_model_quantiles`
       if ``pred_df`` comes from :class:`GLMForecaster`.
    2. Evaluates metrics at three aggregation levels of ``target``:
       - Each individual horizon ``target_t_plus_0 .. target_t_plus_{H-1}``,
       - ``target="all_horizons"``: pooled across all ``(row, horizon)`` pairs,
       - ``target="horizon_sum"`` (when ``include_horizon_sum=True``): per-row sum of actuals
         vs. per-row sum of quantile predictions across all non-missing horizons on that row.
    3. Computes results overall (``group="overall"``) and broken down by ``group_cols`` if provided.
    """
    q_arr = validate_quantile_levels(quantiles)
    target_list = [t for t in target_cols if t in pred_df.columns]
    if not target_list:
        raise ValueError(f"None of the target_cols {list(target_cols)} are present in 'pred_df'.")

    df_with_q = populate_model_quantiles(pred_df, target_list, quantiles=q_arr, tol=tol, inplace=False)
    has_mean = include_mean and all(f"{t}_mu" in df_with_q.columns for t in target_list)

    def _eval_subset(sub: pd.DataFrame, group_label: str, group_dict: dict) -> list[dict]:
        rows_out: list[dict] = []
        y_mat = np.column_stack([sub[t].to_numpy(dtype=np.float64) for t in target_list])
        valid_y = np.isfinite(y_mat)

        # Evaluate each quantile level
        for q in q_arr:
            q_label = f"q{float(q):g}"
            q_mat = np.column_stack(
                [sub[quantile_col_name(t, float(q))].to_numpy(dtype=np.float64) for t in target_list]
            )
            for h, t in enumerate(target_list):
                stat = _compute_quantile_wmape_row(y_mat[:, h], q_mat[:, h], float(q), q_label)
                rows_out.append({"group": group_label, **group_dict, "target": t, **stat})

            stat_all = _compute_quantile_wmape_row(y_mat.ravel(), q_mat.ravel(), float(q), q_label)
            rows_out.append({"group": group_label, **group_dict, "target": "all_horizons", **stat_all})

            if include_horizon_sum:
                pair_ok = valid_y & np.isfinite(q_mat)
                any_ok = pair_ok.any(axis=1)
                y_sum = np.where(any_ok, np.where(pair_ok, y_mat, 0.0).sum(axis=1), np.nan)
                q_sum = np.where(any_ok, np.where(pair_ok, q_mat, 0.0).sum(axis=1), np.nan)
                stat_sum = _compute_quantile_wmape_row(y_sum, q_sum, float(q), q_label)
                rows_out.append({"group": group_label, **group_dict, "target": "horizon_sum", **stat_sum})

        # Evaluate point forecast (<target>_mu)
        if has_mean:
            mu_mat = np.column_stack([sub[f"{t}_mu"].to_numpy(dtype=np.float64) for t in target_list])
            for h, t in enumerate(target_list):
                stat = _compute_quantile_wmape_row(y_mat[:, h], mu_mat[:, h], None, "mean")
                rows_out.append({"group": group_label, **group_dict, "target": t, **stat})

            stat_all = _compute_quantile_wmape_row(y_mat.ravel(), mu_mat.ravel(), None, "mean")
            rows_out.append({"group": group_label, **group_dict, "target": "all_horizons", **stat_all})

            if include_horizon_sum:
                pair_ok = valid_y & np.isfinite(mu_mat)
                any_ok = pair_ok.any(axis=1)
                y_sum = np.where(any_ok, np.where(pair_ok, y_mat, 0.0).sum(axis=1), np.nan)
                mu_sum = np.where(any_ok, np.where(pair_ok, mu_mat, 0.0).sum(axis=1), np.nan)
                stat_sum = _compute_quantile_wmape_row(y_sum, mu_sum, None, "mean")
                rows_out.append({"group": group_label, **group_dict, "target": "horizon_sum", **stat_sum})

        return rows_out

    all_rows = _eval_subset(df_with_q, "overall", {})
    valid_groups = [g for g in (group_cols or []) if g in df_with_q.columns]
    if valid_groups:
        for key, sub in df_with_q.groupby(valid_groups, observed=True):
            key_tuple = key if isinstance(key, tuple) else (key,)
            kd = dict(zip(valid_groups, key_tuple))
            label = "|".join(f"{k}={v}" for k, v in kd.items())
            all_rows.extend(_eval_subset(sub, label, kd))

    return pd.DataFrame(all_rows)
