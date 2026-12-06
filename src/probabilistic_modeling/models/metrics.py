"""
Multi-horizon point and quantile forecast evaluation helpers (`models/metrics.py`).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from probabilistic_modeling.distributions.quantile import (
    DEFAULT_QUANTILES,
    pinball_loss,
    quantile_crps,
    validate_quantile_levels,
)
from probabilistic_modeling.models.contracts import ForecastSchema, quantile_col_name


def compute_forecasting_metrics(
    pred_df: pd.DataFrame,
    target_cols: list[str],
    pred_columns: list[str] | None = None,
    *,
    schema: ForecastSchema | None = None,
) -> pd.DataFrame:
    """
    Computes multi-horizon cumulative point forecast error columns (`actual`, `pred`,
    `under_diff`, `over_diff`, `abs_diff`) in-place on `pred_df`.

    When `pred_columns` is omitted (`None`), resolves the expected-value columns (`<target>_mu`)
    automatically from `schema` or `pred_df.attrs['forecast_schema']`.
    """
    if pred_columns is None:
        resolved_schema = schema or ForecastSchema.from_dataframe(pred_df, target_cols=target_cols)
        pred_columns = resolved_schema.mean_cols(target_cols)

    if len(target_cols) != len(pred_columns):
        raise ValueError(
            f"Number of pred columns ({len(pred_columns)}) does not match "
            f"the number of target columns ({len(target_cols)})."
        )

    target_to_pred = dict(zip(sorted(target_cols), sorted(pred_columns)))
    present_targets = [c for c in target_cols if c in pred_df.columns]

    if not present_targets or pred_df[present_targets].notna().sum().sum() == 0:
        # Production mode: no realized future targets available yet
        pred_df["actual"] = np.nan
        pred_df["pred"] = pred_df[pred_columns].sum(axis=1)
        pred_df["under_diff"] = np.nan
        pred_df["over_diff"] = np.nan
        pred_df["abs_diff"] = np.nan
        return pred_df

    sorted_targets = sorted(target_cols)
    sorted_preds = [target_to_pred[c] for c in sorted_targets]
    t_mat = pred_df[sorted_targets].to_numpy(dtype=np.float64, copy=False)
    p_mat = pred_df[sorted_preds].to_numpy(dtype=np.float64, copy=False)
    valid = ~np.isnan(t_mat)

    actual = np.where(valid, t_mat, 0.0).sum(axis=1)
    pred = np.where(valid, p_mat, 0.0).sum(axis=1)
    pred_df["actual"] = actual
    pred_df["pred"] = pred
    pred_df["under_diff"] = np.maximum(actual - pred, 0.0)
    pred_df["over_diff"] = np.maximum(pred - actual, 0.0)
    pred_df["abs_diff"] = pred_df["under_diff"] + pred_df["over_diff"]
    return pred_df


def evaluate_quantile_forecasts(
    pred_df: pd.DataFrame,
    target_cols: Sequence[str],
    quantiles: Sequence[float] | None = None,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Evaluates multi-horizon quantile forecasts by computing pinball loss, empirical
    coverage `P(y <= q_hat)`, and quantile-approximated CRPS per horizon and quantile level.

    When `quantiles` is omitted (`None`), uses the quantile levels declared in
    `pred_df.attrs['forecast_schema']` (or infers them from `pred_df`).
    """
    if quantiles is None:
        inferred = ForecastSchema.from_dataframe(pred_df, target_cols=target_cols)
        raw_q: Sequence[float] = inferred.quantiles if inferred.quantiles else DEFAULT_QUANTILES
    else:
        raw_q = quantiles

    levels = tuple(float(q) for q in validate_quantile_levels(raw_q))
    group_cols = [c for c in (group_cols or []) if c in pred_df.columns]
    groups = pred_df.groupby(group_cols, observed=True) if group_cols else [((), pred_df)]
    rows = []
    for group_values, gdf in groups:
        group_values = group_values if isinstance(group_values, tuple) else (group_values,)
        for target in target_cols:
            if target not in gdf.columns:
                continue
            mask = gdf[target].notna()
            y = gdf.loc[mask, target].to_numpy(dtype=float)
            if len(y) == 0:
                continue
            q_cols = [quantile_col_name(target, q) for q in levels]
            q_mat = gdf.loc[mask, q_cols].to_numpy(dtype=float)
            crps_mean = float(np.mean(quantile_crps(y, q_mat, levels)))
            for j, q in enumerate(levels):
                q_hat = q_mat[:, j]
                rows.append(
                    {
                        **dict(zip(group_cols, group_values)),
                        "target": target,
                        "quantile": q,
                        "n_obs": len(y),
                        "pinball_loss": float(pinball_loss(y, q_hat, q).mean()),
                        "coverage": float(np.mean(y <= q_hat)),
                        "crps": crps_mean,
                    }
                )
    return pd.DataFrame(rows)
