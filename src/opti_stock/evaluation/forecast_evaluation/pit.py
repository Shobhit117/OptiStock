"""Non-randomized discrete Probability Integral Transform (PIT) evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit, prange

from opti_stock.ddlt import (
    DEFAULT_SUPPORT_TOL,
    _count_pmf_truncated_numba,
    _hurdle_count_pmf_truncated_numba,
    _pmf_crps_scalar_numba,
    _pmf_quantile_scalar_numba,
    _quantiles_to_pmf_numba,
)
from opti_stock.distributions.quantile import (
    DEFAULT_QUANTILES,
    validate_quantile_levels,
)
from opti_stock.evaluation.ddlt_calibration import (
    DEFAULT_CALIBRATION_LEVELS,
    _pit_cdf,
)
from opti_stock.models.contracts import (
    ForecastRepresentation,
    ForecastSchema,
    quantile_col_name,
)


@njit(cache=True)
def _eval_pmf_pit_point(
    p: np.ndarray,
    mn: int,
    yy: float,
    levels: np.ndarray,
    n_bins: int,
    cov_row: np.ndarray,
    pitcov_row: np.ndarray,
    q_row: np.ndarray,
    pit_row: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """
    Evaluate mean, variance, CRPS, squared error, PIT first/second moments, target coverage,
    and PIT histogram bins for a single discrete PMF ``p`` (starting at ``mn`` with unit bin size)
    against realized count ``yy``.
    """
    m = len(p)
    mu = 0.0
    for k in range(m):
        mu += (mn + k) * p[k]
    v = 0.0
    for k in range(m):
        d = (mn + k) - mu
        v += d * d * p[k]

    n_lv = len(levels)
    for a in range(n_lv):
        q_val = _pmf_quantile_scalar_numba(p, mn, 1, levels[a])
        q_row[a] = q_val
        cov_row[a] = 1.0 if yy <= q_val else 0.0

    cr = _pmf_crps_scalar_numba(p, mn, 1, yy)
    se = (yy - mu) * (yy - mu)

    f_lo = 0.0
    f_hi = 0.0
    iy = int(np.floor(yy)) - mn
    if iy >= m:
        f_lo = 1.0
        f_hi = 1.0
    elif iy >= 0:
        c = 0.0
        for k in range(iy):
            c += p[k]
        f_lo = min(c, 1.0)
        f_hi = min(c + p[iy], 1.0)

    for a in range(n_lv):
        pitcov_row[a] = _pit_cdf(levels[a], f_lo, f_hi)

    prev = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            cdf_u = 1.0
        else:
            cdf_u = _pit_cdf((b + 1.0) / n_bins, f_lo, f_hi)
        pit_row[b] = cdf_u - prev
        prev = cdf_u

    # Exact 1st and 2nd moments of Uniform[f_lo, f_hi]
    u_mean = 0.5 * (f_lo + f_hi)
    u_sq = (f_lo * f_lo + f_lo * f_hi + f_hi * f_hi) / 3.0
    return mu, v, cr, se, u_mean, u_sq

@njit(parallel=True, cache=True)
def _glm_pit_kernel(
    y: np.ndarray,
    mu_arr: np.ndarray,
    alpha_arr: np.ndarray,
    levels: np.ndarray,
    n_bins: int,
    tol: float,
):
    """Parallel Numba PIT evaluation kernel for standard Poisson / NB2 GLM forecasts."""
    n = len(y)
    n_lv = len(levels)
    mean = np.full(n, np.nan, dtype=np.float64)
    var = np.full(n, np.nan, dtype=np.float64)
    crps = np.full(n, np.nan, dtype=np.float64)
    sq_err = np.full(n, np.nan, dtype=np.float64)
    u_mean = np.full(n, np.nan, dtype=np.float64)
    u_sq = np.full(n, np.nan, dtype=np.float64)
    coverage = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit_cov = np.full((n, n_lv), np.nan, dtype=np.float64)
    q_out = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit = np.full((n, n_bins), np.nan, dtype=np.float64)

    for i in prange(n):
        yy = y[i]
        mu = mu_arr[i]
        if np.isnan(yy) or np.isnan(mu) or mu < 0.0:
            continue
        p = _count_pmf_truncated_numba(mu, alpha_arr[i], tol)
        m_i, v_i, cr_i, se_i, um_i, usq_i = _eval_pmf_pit_point(
            p, 0, yy, levels, n_bins, coverage[i], pit_cov[i], q_out[i], pit[i]
        )
        mean[i] = m_i
        var[i] = v_i
        crps[i] = cr_i
        sq_err[i] = se_i
        u_mean[i] = um_i
        u_sq[i] = usq_i
    return mean, var, crps, sq_err, u_mean, u_sq, coverage, pit_cov, q_out, pit

@njit(parallel=True, cache=True)
def _hurdle_glm_pit_kernel(
    y: np.ndarray,
    pi_arr: np.ndarray,
    lam_arr: np.ndarray,
    alpha_arr: np.ndarray,
    levels: np.ndarray,
    n_bins: int,
    tol: float,
):
    """Parallel Numba PIT evaluation kernel for Zero-Hurdle Poisson / NB2 GLM forecasts."""
    n = len(y)
    n_lv = len(levels)
    mean = np.full(n, np.nan, dtype=np.float64)
    var = np.full(n, np.nan, dtype=np.float64)
    crps = np.full(n, np.nan, dtype=np.float64)
    sq_err = np.full(n, np.nan, dtype=np.float64)
    u_mean = np.full(n, np.nan, dtype=np.float64)
    u_sq = np.full(n, np.nan, dtype=np.float64)
    coverage = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit_cov = np.full((n, n_lv), np.nan, dtype=np.float64)
    q_out = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit = np.full((n, n_bins), np.nan, dtype=np.float64)

    for i in prange(n):
        yy = y[i]
        pi = pi_arr[i]
        lam = lam_arr[i]
        if np.isnan(yy) or np.isnan(pi) or np.isnan(lam) or pi < 0.0 or lam < 0.0:
            continue
        p = _hurdle_count_pmf_truncated_numba(pi, lam, alpha_arr[i], tol)
        m_i, v_i, cr_i, se_i, um_i, usq_i = _eval_pmf_pit_point(
            p, 0, yy, levels, n_bins, coverage[i], pit_cov[i], q_out[i], pit[i]
        )
        mean[i] = m_i
        var[i] = v_i
        crps[i] = cr_i
        sq_err[i] = se_i
        u_mean[i] = um_i
        u_sq[i] = usq_i
    return mean, var, crps, sq_err, u_mean, u_sq, coverage, pit_cov, q_out, pit

@njit(parallel=True, cache=True)
def _quantile_pit_kernel(
    y: np.ndarray,
    q_mat: np.ndarray,
    q_levels: np.ndarray,
    levels: np.ndarray,
    n_bins: int,
    tol: float,
):
    """
    Parallel Numba PIT evaluation kernel for quantile-regression forecasters
    (:class:`CatBoostQuantileForecaster` and :class:`EmpiricalQuantileForecaster`), converting
    each row's quantile grid into a discrete PMF via :func:`_quantiles_to_pmf_numba`.
    """
    n = len(y)
    n_lv = len(levels)
    mean = np.full(n, np.nan, dtype=np.float64)
    var = np.full(n, np.nan, dtype=np.float64)
    crps = np.full(n, np.nan, dtype=np.float64)
    sq_err = np.full(n, np.nan, dtype=np.float64)
    u_mean = np.full(n, np.nan, dtype=np.float64)
    u_sq = np.full(n, np.nan, dtype=np.float64)
    coverage = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit_cov = np.full((n, n_lv), np.nan, dtype=np.float64)
    q_out = np.full((n, n_lv), np.nan, dtype=np.float64)
    pit = np.full((n, n_bins), np.nan, dtype=np.float64)

    for i in prange(n):
        yy = y[i]
        if np.isnan(yy) or np.isnan(q_mat[i, 0]):
            continue
        p, mn = _quantiles_to_pmf_numba(q_levels, q_mat[i], tol, -1)
        m_i, v_i, cr_i, se_i, um_i, usq_i = _eval_pmf_pit_point(
            p, mn, yy, levels, n_bins, coverage[i], pit_cov[i], q_out[i], pit[i]
        )
        mean[i] = m_i
        var[i] = v_i
        crps[i] = cr_i
        sq_err[i] = se_i
        u_mean[i] = um_i
        u_sq[i] = usq_i
    return mean, var, crps, sq_err, u_mean, u_sq, coverage, pit_cov, q_out, pit

def compute_pit_uniformity_metrics(
    pit_mass: np.ndarray,
    u_mean: float | None = None,
    u_sq: float | None = None,
) -> dict[str, float]:
    """
    Compute summary diagnostics measuring how closely a discrete PIT distribution matches
    ``Uniform(0, 1)``.

    Metrics returned
    ----------------
    - ``pit_mean``: Expected PIT value ``E[U]`` (calibrated = ``0.5``; ``> 0.5`` indicates
      systematic under-prediction, ``< 0.5`` indicates systematic over-prediction).
    - ``pit_std``: Standard deviation ``sqrt(Var(U))`` (calibrated = ``1 / sqrt(12) ~= 0.2887``;
      ``> 0.2887`` indicates under-dispersed/too-narrow forecasts, ``< 0.2887`` indicates
      over-dispersed/too-wide forecasts).
    - ``pit_mae``: Mean absolute deviation of histogram bin densities from ``1.0``
      (``mean(|density_b - 1.0|)``, calibrated = ``0.0``).
    - ``pit_rmse``: Root mean squared deviation of bin densities from ``1.0``
      (``sqrt(mean((density_b - 1.0)^2))``, calibrated = ``0.0``).
    - ``pit_ks``: Maximum absolute deviation between the empirical PIT CDF and the uniform
      diagonal ``u`` across bin boundaries (Kolmogorov-Smirnov distance, calibrated = ``0.0``).
    - ``pit_tail_lower``: Relative density in the lowest bin ``[0, 1/B]`` (calibrated = ``1.0``).
    - ``pit_tail_upper``: Relative density in the highest bin ``[1 - 1/B, 1]`` (calibrated = ``1.0``).
    """
    n_bins = len(pit_mass)
    if n_bins == 0 or not np.all(np.isfinite(pit_mass)):
        return {
            "pit_mean": np.nan,
            "pit_std": np.nan,
            "pit_mae": np.nan,
            "pit_rmse": np.nan,
            "pit_ks": np.nan,
            "pit_tail_upper": np.nan,
            "pit_tail_lower": np.nan,
        }

    density = pit_mass * n_bins
    pit_mae = float(np.mean(np.abs(density - 1.0)))
    pit_rmse = float(np.sqrt(np.mean((density - 1.0) ** 2)))
    cdf_emp = np.cumsum(pit_mass)
    cdf_uni = np.arange(1, n_bins + 1, dtype=np.float64) / n_bins
    pit_ks = float(np.max(np.abs(cdf_emp - cdf_uni)))

    if u_mean is None or not np.isfinite(u_mean):
        centers = (np.arange(n_bins, dtype=np.float64) + 0.5) / n_bins
        u_mean = float(np.sum(pit_mass * centers))
    if u_sq is None or not np.isfinite(u_sq):
        lo = np.arange(n_bins, dtype=np.float64) / n_bins
        hi = (np.arange(n_bins, dtype=np.float64) + 1.0) / n_bins
        u_sq = float(np.sum(pit_mass * (lo * lo + lo * hi + hi * hi) / 3.0))

    pit_var = max(float(u_sq) - float(u_mean) ** 2, 0.0)
    return {
        "pit_mean": float(u_mean),
        "pit_std": float(np.sqrt(pit_var)),
        "pit_mae": pit_mae,
        "pit_rmse": pit_rmse,
        "pit_ks": pit_ks,
        "pit_tail_upper": float(density[-1]),
        "pit_tail_lower": float(density[0]),
    }

@dataclass
class ForecastPITResult:
    """
    Container for the outputs of :func:`evaluate_forecast_pit`.

    Attributes
    ----------
    summary_df : pd.DataFrame
        Overall, per-horizon, and per-group PIT summary metrics (`n_obs`, `mean_pred`,
        `mean_realized`, `bias_pct`, `crps`, `dispersion_ratio`, `pit_mean`, `pit_std`,
        `pit_mae`, `pit_rmse`, `pit_ks`, `pit_tail_upper`, `pit_tail_lower`).
    coverage_df : pd.DataFrame
        Quantile coverage and discrete PIT coverage table (`group`, `target`, `level`,
        `coverage`, `pit_coverage`, `gap_pp`, `n_obs`).
    pit_df : pd.DataFrame
        Non-randomized discrete PIT histogram (`group`, `target`, `bin`, `lower`, `upper`,
        `mass`, `density`).
    levels : tuple[float, ...]
        Target calibration levels evaluated.
    """

    summary_df: pd.DataFrame
    coverage_df: pd.DataFrame
    pit_df: pd.DataFrame
    levels: tuple[float, ...] = field(default=DEFAULT_CALIBRATION_LEVELS)

    def report(self) -> str:
        """Format a compact human-readable text report of the pooled (`all_horizons`) PIT results."""
        overall = self.summary_df[
            (self.summary_df["group"] == "overall") & (self.summary_df["target"] == "all_horizons")
        ]
        cov = self.coverage_df[
            (self.coverage_df["group"] == "overall") & (self.coverage_df["target"] == "all_horizons")
        ]
        pit = self.pit_df[
            (self.pit_df["group"] == "overall") & (self.pit_df["target"] == "all_horizons")
        ]
        lines = ["Forecast PIT Evaluation (all_horizons)", "======================================"]
        cols = [
            "n_obs",
            "mean_pred",
            "mean_realized",
            "bias_pct",
            "crps",
            "dispersion_ratio",
            "pit_mean",
            "pit_std",
            "pit_mae",
            "pit_ks",
            "pit_tail_upper",
        ]
        lines.append(overall[[c for c in cols if c in overall.columns]].to_string(index=False))
        lines.append("")
        lines.append(cov[["level", "coverage", "pit_coverage", "gap_pp"]].to_string(index=False))
        lines.append("")
        lines.append(
            "PIT density by decile (1.0 = calibrated): "
            + " ".join(f"{v:.2f}" for v in pit["density"].to_numpy())
        )
        return "\n".join(lines)

def evaluate_forecast_pit(
    pred_df: pd.DataFrame,
    target_cols: Sequence[str],
    levels: Sequence[float] = DEFAULT_CALIBRATION_LEVELS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    group_cols: Sequence[str] | None = None,
    include_by_horizon: bool = True,
    n_pit_bins: int = 10,
    tol: float = DEFAULT_SUPPORT_TOL,
) -> ForecastPITResult:
    """
    Evaluate non-randomized discrete Probability Integral Transform (PIT) distributions
    across all forecast horizons for any forecaster in the library.

    How predictive distributions are reconstructed per model family
    ---------------------------------------------------------------
    1. **Zero-Hurdle GLM** (``<target>_pi`` and ``<target>_lambda`` columns present):
       Uses the exact zero-hurdle Poisson / NB2 PMF via :func:`_hurdle_glm_pit_kernel`.
    2. **Standard GLM** (``<target>_mu`` and ``<target>_alpha`` columns present without quantile grid):
       Uses the exact Poisson / NB2 PMF via :func:`_glm_pit_kernel`.
    3. **Quantile Forecasters** (:class:`CatBoostQuantileForecaster`, :class:`EmpiricalQuantileForecaster`
       with ``<target>_q<level>`` columns):
       Reconstructs each row's discrete PMF via piecewise-linear quantile interpolation
       (:func:`_quantile_Row_pmf_numba` inside :func:`_quantile_pit_kernel`).
    """
    levels_arr = np.asarray(sorted(levels), dtype=np.float64)
    target_list = [t for t in target_cols if t in pred_df.columns]
    if not target_list:
        raise ValueError(f"None of the target_cols {list(target_cols)} are present in 'pred_df'.")

    n_rows = len(pred_df)
    n_horizons = len(target_list)
    n_lv = len(levels_arr)
    n_bins = int(n_pit_bins)

    q_arr = validate_quantile_levels(quantiles)
    schema = ForecastSchema.from_dataframe(pred_df, target_cols=target_list, quantiles=q_arr)
    has_hurdle_cols = all(
        schema.pi_col(t) in pred_df.columns and schema.lambda_col(t) in pred_df.columns for t in target_list
    )
    has_glm_alpha = any(schema.alpha_col(t) in pred_df.columns for t in target_list)
    has_mu_cols = all(schema.mean_col(t) in pred_df.columns for t in target_list)
    has_q_cols = all(
        quantile_col_name(t, float(q)) in pred_df.columns for t in target_list for q in q_arr
    )

    y_mat = np.column_stack([pred_df[t].to_numpy(dtype=np.float64) for t in target_list])
    y_flat = np.ascontiguousarray(y_mat.ravel(), dtype=np.float64)
    n_total = n_rows * n_horizons

    mean_f = np.full(n_total, np.nan, dtype=np.float64)
    var_f = np.full(n_total, np.nan, dtype=np.float64)
    crps_f = np.full(n_total, np.nan, dtype=np.float64)
    sq_f = np.full(n_total, np.nan, dtype=np.float64)
    um_f = np.full(n_total, np.nan, dtype=np.float64)
    usq_f = np.full(n_total, np.nan, dtype=np.float64)
    cov_f = np.full((n_total, n_lv), np.nan, dtype=np.float64)
    pitcov_f = np.full((n_total, n_lv), np.nan, dtype=np.float64)
    pit_f = np.full((n_total, n_bins), np.nan, dtype=np.float64)
    assigned = np.zeros(n_total, dtype=bool)

    alpha_flat = np.ascontiguousarray(
        np.column_stack(
            [
                pred_df[f"{t}_alpha"].to_numpy(dtype=np.float64)
                if f"{t}_alpha" in pred_df.columns
                else np.full(n_rows, np.nan, dtype=np.float64)
                for t in target_list
            ]
        ).ravel()
    )

    # 1. Zero-Hurdle GLM entries (supports both pure hurdle DataFrames and hybrid router DataFrames):
    if has_hurdle_cols:
        pi_flat = np.ascontiguousarray(
            np.column_stack([pred_df[f"{t}_pi"].to_numpy(dtype=np.float64) for t in target_list]).ravel()
        )
        lam_flat = np.ascontiguousarray(
            np.column_stack([pred_df[f"{t}_lambda"].to_numpy(dtype=np.float64) for t in target_list]).ravel()
        )
        h_mask = np.isfinite(pi_flat) & np.isfinite(lam_flat)
        if np.any(h_mask):
            idx_h = np.flatnonzero(h_mask)
            m1, v1, c1, s1, um1, usq1, cv1, pcv1, _, pt1 = _hurdle_glm_pit_kernel(
                np.ascontiguousarray(y_flat[idx_h]),
                np.ascontiguousarray(pi_flat[idx_h]),
                np.ascontiguousarray(lam_flat[idx_h]),
                np.ascontiguousarray(alpha_flat[idx_h]),
                levels_arr,
                n_bins,
                float(tol),
            )
            mean_f[idx_h], var_f[idx_h], crps_f[idx_h], sq_f[idx_h] = m1, v1, c1, s1
            um_f[idx_h], usq_f[idx_h], cov_f[idx_h], pitcov_f[idx_h], pit_f[idx_h] = um1, usq1, cv1, pcv1, pt1
            assigned[idx_h] = True

    # 2. Quantile-grid entries (resolved from typed ForecastSchema, hybrid route_map, or legacy fallback):
    schema_q_flag: np.ndarray | None = None
    if schema.is_quantiles:
        schema_q_flag = np.ones(n_total, dtype=bool)
    elif schema.is_parametric:
        schema_q_flag = np.zeros(n_total, dtype=bool)
    elif schema.is_hybrid and schema.route_col and schema.route_col in pred_df.columns:
        route_map = schema.route_map
        row_routes = pred_df[schema.route_col].astype(str).to_numpy()
        row_is_q = np.array(
            [route_map.get(r) == ForecastRepresentation.QUANTILES.value for r in row_routes],
            dtype=bool,
        )
        schema_q_flag = np.repeat(row_is_q, n_horizons)
    elif "_pit_use_quantiles" in pred_df.columns:
        schema_q_flag = np.repeat(pred_df["_pit_use_quantiles"].fillna(False).to_numpy(dtype=bool), n_horizons)

    is_router_intermittent = (
        np.repeat((pred_df["model_route"].astype(str).to_numpy() == "intermittent"), n_horizons)
        if "model_route" in pred_df.columns
        else np.zeros(n_total, dtype=bool)
    )
    prefer_q = (
        schema_q_flag
        if schema_q_flag is not None
        else (is_router_intermittent | (~np.isfinite(alpha_flat) & has_hurdle_cols) | np.full(n_total, not has_glm_alpha, dtype=bool))
    )
    if has_q_cols and np.any(~assigned & (prefer_q | (not has_mu_cols))):
        q_3d = np.empty((n_rows, n_horizons, len(q_arr)), dtype=np.float64)
        for h, t in enumerate(target_list):
            for k, q in enumerate(q_arr):
                q_3d[:, h, k] = pred_df[quantile_col_name(t, float(q))].to_numpy(dtype=np.float64)
        q_flat = q_3d.reshape(n_total, len(q_arr))
        q_mask = (~assigned) & np.isfinite(q_flat[:, 0]) & (prefer_q | (not has_mu_cols))
        if np.any(q_mask):
            idx_q = np.flatnonzero(q_mask)
            m2, v2, c2, s2, um2, usq2, cv2, pcv2, _, pt2 = _quantile_pit_kernel(
                np.ascontiguousarray(y_flat[idx_q]),
                np.ascontiguousarray(q_flat[idx_q]),
                np.ascontiguousarray(q_arr, dtype=np.float64),
                levels_arr,
                n_bins,
                float(tol),
            )
            mean_f[idx_q], var_f[idx_q], crps_f[idx_q], sq_f[idx_q] = m2, v2, c2, s2
            um_f[idx_q], usq_f[idx_q], cov_f[idx_q], pitcov_f[idx_q], pit_f[idx_q] = um2, usq2, cv2, pcv2, pt2
            assigned[idx_q] = True

    # 3. Standard Poisson / NB2 GLM entries for any remaining rows:
    if has_mu_cols and np.any(~assigned):
        mu_flat = np.ascontiguousarray(
            np.column_stack([pred_df[f"{t}_mu"].to_numpy(dtype=np.float64) for t in target_list]).ravel()
        )
        g_mask = (~assigned) & np.isfinite(mu_flat)
        if np.any(g_mask):
            idx_g = np.flatnonzero(g_mask)
            m3, v3, c3, s3, um3, usq3, cv3, pcv3, _, pt3 = _glm_pit_kernel(
                np.ascontiguousarray(y_flat[idx_g]),
                np.ascontiguousarray(mu_flat[idx_g]),
                np.ascontiguousarray(alpha_flat[idx_g]),
                levels_arr,
                n_bins,
                float(tol),
            )
            mean_f[idx_g], var_f[idx_g], crps_f[idx_g], sq_f[idx_g] = m3, v3, c3, s3
            um_f[idx_g], usq_f[idx_g], cov_f[idx_g], pitcov_f[idx_g], pit_f[idx_g] = um3, usq3, cv3, pcv3, pt3
            assigned[idx_g] = True

    # Reshape back to (n_rows, n_horizons, ...)
    mean_mat = mean_f.reshape(n_rows, n_horizons)
    var_mat = var_f.reshape(n_rows, n_horizons)
    crps_mat = crps_f.reshape(n_rows, n_horizons)
    sq_mat = sq_f.reshape(n_rows, n_horizons)
    um_mat = um_f.reshape(n_rows, n_horizons)
    usq_mat = usq_f.reshape(n_rows, n_horizons)
    cov_3d = cov_f.reshape(n_rows, n_horizons, n_lv)
    pitcov_3d = pitcov_f.reshape(n_rows, n_horizons, n_lv)
    pit_3d = pit_f.reshape(n_rows, n_horizons, n_bins)

    def _agg_slice(
        mask_2d: np.ndarray,
        group_label: str,
        group_dict: dict,
        target_label: str,
    ) -> tuple[dict, list[dict], list[dict]]:
        n_obs = int(mask_2d.sum())
        if n_obs == 0:
            uni = compute_pit_uniformity_metrics(np.full(n_bins, np.nan))
            summ = {
                "group": group_label,
                **group_dict,
                "target": target_label,
                "n_obs": 0,
                "mean_pred": np.nan,
                "mean_realized": np.nan,
                "bias_pct": np.nan,
                "crps": np.nan,
                "dispersion_ratio": np.nan,
                **uni,
            }
            cov_rows = [
                {
                    "group": group_label,
                    **group_dict,
                    "target": target_label,
                    "level": float(lv),
                    "coverage": np.nan,
                    "pit_coverage": np.nan,
                    "gap_pp": np.nan,
                    "n_obs": 0,
                }
                for lv in levels_arr
            ]
            pit_rows = [
                {
                    "group": group_label,
                    **group_dict,
                    "target": target_label,
                    "bin": b,
                    "lower": b / n_bins,
                    "upper": (b + 1) / n_bins,
                    "mass": np.nan,
                    "density": np.nan,
                }
                for b in range(n_bins)
            ]
            return summ, cov_rows, pit_rows

        mp = float(mean_mat[mask_2d].mean())
        mr = float(y_mat[mask_2d].mean())
        v_sum = float(var_mat[mask_2d].sum())
        se_sum = float(sq_mat[mask_2d].sum())
        pit_mass = pit_3d[mask_2d].mean(axis=0)
        u_mean_val = float(um_mat[mask_2d].mean())
        u_sq_val = float(usq_mat[mask_2d].mean())
        uni = compute_pit_uniformity_metrics(pit_mass, u_mean=u_mean_val, u_sq=u_sq_val)

        summ = {
            "group": group_label,
            **group_dict,
            "target": target_label,
            "n_obs": n_obs,
            "mean_pred": mp,
            "mean_realized": mr,
            "bias_pct": 100.0 * (mp - mr) / mr if mr > 0.0 else np.nan,
            "crps": float(crps_mat[mask_2d].mean()),
            "dispersion_ratio": se_sum / v_sum if v_sum > 0.0 else np.nan,
            **uni,
        }
        cov_m = cov_3d[mask_2d].mean(axis=0)
        pitcov_m = pitcov_3d[mask_2d].mean(axis=0)
        cov_rows = [
            {
                "group": group_label,
                **group_dict,
                "target": target_label,
                "level": float(lv),
                "coverage": float(cov_m[a]),
                "pit_coverage": float(pitcov_m[a]),
                "gap_pp": 100.0 * (float(pitcov_m[a]) - float(lv)),
                "n_obs": n_obs,
            }
            for a, lv in enumerate(levels_arr)
        ]
        pit_rows = [
            {
                "group": group_label,
                **group_dict,
                "target": target_label,
                "bin": b,
                "lower": b / n_bins,
                "upper": (b + 1) / n_bins,
                "mass": float(pit_mass[b]),
                "density": float(pit_mass[b] * n_bins),
            }
            for b in range(n_bins)
        ]
        return summ, cov_rows, pit_rows

    valid_2d = np.isfinite(mean_mat) & np.isfinite(y_mat)
    summaries: list[dict] = []
    cov_all: list[dict] = []
    pit_all: list[dict] = []

    def _collect_for_row_mask(row_mask: np.ndarray, group_label: str, group_dict: dict) -> None:
        mask_all = valid_2d & row_mask[:, None]
        s, cv, pt = _agg_slice(mask_all, group_label, group_dict, "all_horizons")
        summaries.append(s)
        cov_all.extend(cv)
        pit_all.extend(pt)
        if include_by_horizon:
            for h, t in enumerate(target_list):
                mask_h = np.zeros_like(valid_2d, dtype=bool)
                mask_h[:, h] = valid_2d[:, h] & row_mask
                sh, cvh, pth = _agg_slice(mask_h, group_label, group_dict, t)
                summaries.append(sh)
                cov_all.extend(cvh)
                pit_all.extend(pth)

    _collect_for_row_mask(np.ones(n_rows, dtype=bool), "overall", {})
    valid_groups = [g for g in (group_cols or []) if g in pred_df.columns]
    if valid_groups:
        row_positions = pd.Series(np.arange(n_rows), index=pred_df.index)
        for key, sub_idx in row_positions.groupby([pred_df[g] for g in valid_groups], observed=True):
            key_tuple = key if isinstance(key, tuple) else (key,)
            kd = dict(zip(valid_groups, key_tuple))
            label = "|".join(f"{k}={v}" for k, v in kd.items())
            rmask = np.zeros(n_rows, dtype=bool)
            rmask[sub_idx.to_numpy()] = True
            _collect_for_row_mask(rmask, label, kd)

    return ForecastPITResult(
        summary_df=pd.DataFrame(summaries),
        coverage_df=pd.DataFrame(cov_all),
        pit_df=pd.DataFrame(pit_all),
        levels=tuple(float(x) for x in levels_arr),
    )
