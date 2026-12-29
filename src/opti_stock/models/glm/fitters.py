"""Fast L-BFGS-B GLM stage fitters and `train_single_glm`."""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from opti_stock.models.glm.kernels import (
    _logit_nll_and_grad_eta,
    _nb2_nll_and_grad_eta,
    _poisson_nll_and_grad_eta,
    _ztnb2_nll_and_grad_eta,
    _ztp_nll_and_grad_eta,
)

logger = logging.getLogger(__name__)


def _build_design_matrix(df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    Constructs a contiguous `float64` design matrix `X` with column 0 = `1.0` (`Intercept`)
    followed by all non-constant active columns in `feature_cols`, bypassing Patsy formula parsing.
    """
    n_rows = len(df)
    present = [f for f in feature_cols if f in df.columns]
    if not present or n_rows <= 2:
        return np.ones((n_rows, 1), dtype=np.float64), []

    raw_X = df[present].to_numpy(dtype=np.float64, copy=False)
    col_min = np.nanmin(raw_X, axis=0)
    col_max = np.nanmax(raw_X, axis=0)
    keep_mask = np.isfinite(col_min) & np.isfinite(col_max) & (col_max > col_min)
    active_idx = np.flatnonzero(keep_mask)
    if len(active_idx) == 0 or n_rows <= len(active_idx) + 1:
        return np.ones((n_rows, 1), dtype=np.float64), []

    active_features = [present[i] for i in active_idx]
    X = np.empty((n_rows, 1 + len(active_idx)), dtype=np.float64)
    X[:, 0] = 1.0
    X[:, 1:] = raw_X[:, active_idx]
    return X, active_features

def _prepare_weights(n: int, sample_weight: np.ndarray | None) -> np.ndarray:
    """Return a contiguous positive float64 weight vector of length `n`."""
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    w = np.ascontiguousarray(sample_weight, dtype=np.float64)
    if len(w) != n:
        raise ValueError(f"Expected sample_weight of length {n}, got {len(w)}.")
    return np.maximum(w, 0.0)

def _fit_logit_fast(
    y_bin: np.ndarray,
    X: np.ndarray,
    reg_alpha: float = 0.0,
    l1_wt: float = 0.0,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fits (optionally weighted) binary Logistic Regression via L-BFGS-B using compiled Numba gradients."""
    k = X.shape[1]
    w = _prepare_weights(len(y_bin), sample_weight)
    w_sum = float(w.sum())
    p_bar = float(np.clip(float(np.dot(w, y_bin)) / max(w_sum, 1e-12), 1e-6, 1.0 - 1e-6))
    beta0 = np.zeros(k, dtype=np.float64)
    beta0[0] = math.log(p_bar / (1.0 - p_bar))
    l2_pen = float(reg_alpha) * (1.0 - float(l1_wt)) if reg_alpha > 0.0 else 0.0

    def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll, grad_eta = _logit_nll_and_grad_eta(y_bin, eta, w)
        grad_beta = X.T @ grad_eta
        if l2_pen > 0.0:
            nll += 0.5 * l2_pen * float(np.dot(beta[1:], beta[1:]))
            grad_beta[1:] += l2_pen * beta[1:]
        return float(nll), grad_beta

    bounds = [(-30.0, 30.0)] * k
    res = minimize(_obj, beta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 150, "ftol": 1e-9})
    if res.x is not None and np.all(np.isfinite(res.x)) and np.all(np.abs(res.x) < 50.0):
        return res.x
    return None

def _fit_poisson_fast(
    y: np.ndarray,
    X: np.ndarray,
    reg_alpha: float = 0.0,
    l1_wt: float = 0.0,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fits (optionally weighted) standard Poisson Regression via L-BFGS-B using compiled Numba gradients."""
    k = X.shape[1]
    w = _prepare_weights(len(y), sample_weight)
    w_sum = float(w.sum())
    mu0 = max(float(np.dot(w, y)) / max(w_sum, 1e-12), 1e-4)
    beta0 = np.zeros(k, dtype=np.float64)
    beta0[0] = math.log(mu0)
    l2_pen = float(reg_alpha) * (1.0 - float(l1_wt)) if reg_alpha > 0.0 else 0.0

    def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll, grad_eta = _poisson_nll_and_grad_eta(y, eta, w)
        grad_beta = X.T @ grad_eta
        if l2_pen > 0.0:
            nll += 0.5 * l2_pen * float(np.dot(beta[1:], beta[1:]))
            grad_beta[1:] += l2_pen * beta[1:]
        return float(nll), grad_beta

    bounds = [(-30.0, 30.0)] * k
    res = minimize(_obj, beta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 150, "ftol": 1e-9})
    if res.x is not None and np.all(np.isfinite(res.x)) and np.all(np.abs(res.x) < 50.0):
        return res.x
    return None

def _fit_nb2_fast(
    y: np.ndarray,
    X: np.ndarray,
    reg_alpha: float = 0.0,
    l1_wt: float = 0.0,
    init_beta: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float | None]:
    """Fits (optionally weighted) standard Negative Binomial (NB2) via L-BFGS-B using compiled Numba gradients."""
    k = X.shape[1]
    w = _prepare_weights(len(y), sample_weight)
    w_sum = max(float(w.sum()), 1e-12)
    y_mean = float(np.dot(w, y)) / w_sum
    y_var = float(np.dot(w, (y - y_mean) ** 2)) / w_sum if len(y) > 1 else y_mean
    alpha0 = max((y_var - y_mean) / max(y_mean * y_mean, 1e-2), 0.1)
    alpha0 = float(np.clip(alpha0, 1e-3, 50.0))

    theta0 = np.zeros(k + 1, dtype=np.float64)
    if init_beta is not None and len(init_beta) == k:
        theta0[:k] = np.clip(init_beta, -25.0, 25.0)
    else:
        theta0[0] = math.log(max(y_mean, 1e-4))
    theta0[k] = math.log(alpha0)
    l2_pen = float(reg_alpha) * (1.0 - float(l1_wt)) if reg_alpha > 0.0 else 0.0

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = theta[:k]
        log_alpha = float(theta[k])
        eta = X @ beta
        nll, grad_eta, grad_tau = _nb2_nll_and_grad_eta(y, eta, log_alpha, w)
        grad = np.empty(k + 1, dtype=np.float64)
        grad[:k] = X.T @ grad_eta
        grad[k] = grad_tau
        if l2_pen > 0.0:
            nll += 0.5 * l2_pen * float(np.dot(beta[1:], beta[1:]))
            grad[1:k] += l2_pen * beta[1:]
        return float(nll), grad

    bounds = [*([(-30.0, 30.0)] * k), (-11.5, 9.2)]
    res = minimize(_obj, theta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-9})
    if res.x is None or not np.all(np.isfinite(res.x)):
        return None, None
    beta_hat = res.x[:k]
    alpha_hat = float(math.exp(float(res.x[k])))
    if not np.all(np.abs(beta_hat) < 50.0) or not (1e-5 < alpha_hat < 1e4):
        return None, None
    return beta_hat, alpha_hat

def _fit_hurdle_binary_stage(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    regularization_alpha: float | None = None,
    l1_wt: float = 0.0,
) -> tuple[dict[str, float], Any]:
    """
    Fits the binary hurdle stage `P(Y > 0 | X)` using compiled Numba analytical gradients + L-BFGS-B
    (`_fit_logit_fast`), honoring `sample_weight` if present on `train_df` (e.g. from `downsample_zeros_frac`).
    """
    zero_coefs = {str(f): 0.0 for f in feature_cols}
    if len(train_df) == 0:
        return {"Intercept": -30.0, **zero_coefs}, None

    y_raw = train_df[target_col].to_numpy(dtype=np.float64, copy=False)
    y_bin = np.ascontiguousarray(
        np.where(y_raw >= 1.0, 1.0, np.clip(y_raw, 0.0, 1.0)), dtype=np.float64
    )
    n_pos = int((y_bin > 0.0).sum())
    if n_pos == 0:
        return {"Intercept": -30.0, **zero_coefs}, None
    if bool(np.all(y_bin >= 1.0 - 1e-12)):
        return {"Intercept": 30.0, **zero_coefs}, None

    w = (
        np.ascontiguousarray(train_df["sample_weight"].to_numpy(dtype=np.float64, copy=False))
        if "sample_weight" in train_df.columns
        else None
    )
    X, active_features = _build_design_matrix(train_df, feature_cols)
    if n_pos <= len(active_features) + 1 or (len(train_df) - n_pos) <= len(active_features) + 1:
        X = np.ones((len(train_df), 1), dtype=np.float64)
        active_features = []
    col_names = ["Intercept", *active_features]
    reg_a = float(regularization_alpha) if regularization_alpha is not None and regularization_alpha > 0.0 else 0.0

    params_dict: dict[str, float] | None = None
    if reg_a > 0.0 and float(l1_wt) > 0.0 and w is None:
        try:
            import statsmodels.api as sm

            logit_model = sm.Logit(y_bin, X)
            res = logit_model.fit_regularized(
                alpha=reg_a, L1_wt=float(l1_wt), maxiter=100, disp=False
            )
            raw_vals = np.asarray(res.params, dtype=np.float64)
            if np.all(np.isfinite(raw_vals)):
                params_dict = {
                    col_names[i]: float(np.clip(raw_vals[i], -30.0, 30.0))
                    for i in range(len(col_names))
                }
        except Exception:
            params_dict = None

    if params_dict is None:
        beta_hat = _fit_logit_fast(y_bin, X, reg_alpha=reg_a, l1_wt=l1_wt, sample_weight=w)
        n_min_class = min(n_pos, len(train_df) - n_pos)
        if len(active_features) > 0 and (
            beta_hat is None
            or float(np.max(np.abs(beta_hat[1:]))) > 5.0
            or (reg_a == 0.0 and n_min_class < 20 * len(active_features))
        ):
            reg_a_eff = max(reg_a, 1e-2, 1.0 / max(float(n_min_class), 1.0))
            beta_hat = _fit_logit_fast(y_bin, X, reg_alpha=reg_a_eff, l1_wt=0.0, sample_weight=w)
            if beta_hat is not None and float(np.max(np.abs(beta_hat[1:]))) > 5.0:
                beta_hat = None
        if beta_hat is not None:
            params_dict = {col_names[i]: float(beta_hat[i]) for i in range(len(col_names))}

    if params_dict is None:
        p_mean = (
            float(np.dot(w, y_bin)) / max(float(w.sum()), 1e-12)
            if w is not None
            else float(y_bin.mean())
        )
        p_bar = float(np.clip(p_mean, 1e-6, 1.0 - 1e-6))
        return {"Intercept": float(np.log(p_bar / (1.0 - p_bar))), **zero_coefs}, None

    hurdle_params = {
        "Intercept": float(params_dict.get("Intercept", 0.0)),
        **{str(f): float(params_dict.get(f, 0.0)) for f in feature_cols},
    }
    return hurdle_params, None

def _fit_ztp_fast(
    y: np.ndarray,
    X: np.ndarray,
    reg_alpha: float = 0.0,
    l1_wt: float = 0.0,
) -> np.ndarray | None:
    """Fits Zero-Truncated Poisson via L-BFGS-B using compiled analytical gradients."""
    k = X.shape[1]
    mu0 = max(float(y.mean()) - 1.0, 0.1)
    beta0 = np.zeros(k, dtype=np.float64)
    beta0[0] = math.log(mu0)
    l2_pen = float(reg_alpha) * (1.0 - float(l1_wt)) if reg_alpha > 0.0 else 0.0

    def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        nll, grad_eta = _ztp_nll_and_grad_eta(y, eta)
        grad_beta = X.T @ grad_eta
        if l2_pen > 0.0:
            nll += 0.5 * l2_pen * float(np.dot(beta[1:], beta[1:]))
            grad_beta[1:] += l2_pen * beta[1:]
        return float(nll), grad_beta

    bounds = [(-30.0, 30.0)] * k
    res = minimize(_obj, beta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 150, "ftol": 1e-9})
    if res.x is not None and np.all(np.isfinite(res.x)) and np.all(np.abs(res.x) < 50.0):
        return res.x
    return None

def _fit_ztnb2_fast(
    y: np.ndarray,
    X: np.ndarray,
    reg_alpha: float = 0.0,
    l1_wt: float = 0.0,
    init_beta: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float | None]:
    """Fits Zero-Truncated Negative Binomial (NB2) via L-BFGS-B using compiled analytical gradients."""
    k = X.shape[1]
    y_mean = float(y.mean())
    y_var = float(y.var()) if len(y) > 1 else y_mean
    alpha0 = max((y_var - y_mean) / max(y_mean * y_mean, 1e-2), 0.1)
    alpha0 = float(np.clip(alpha0, 1e-3, 50.0))

    theta0 = np.zeros(k + 1, dtype=np.float64)
    if init_beta is not None and len(init_beta) == k:
        theta0[:k] = np.clip(init_beta, -25.0, 25.0)
    else:
        theta0[0] = math.log(max(y_mean - 1.0, 0.1))
    theta0[k] = math.log(alpha0)
    l2_pen = float(reg_alpha) * (1.0 - float(l1_wt)) if reg_alpha > 0.0 else 0.0

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = theta[:k]
        log_alpha = float(theta[k])
        eta = X @ beta
        nll, grad_eta, grad_tau = _ztnb2_nll_and_grad_eta(y, eta, log_alpha)
        grad = np.empty(k + 1, dtype=np.float64)
        grad[:k] = X.T @ grad_eta
        grad[k] = grad_tau
        if l2_pen > 0.0:
            nll += 0.5 * l2_pen * float(np.dot(beta[1:], beta[1:]))
            grad[1:k] += l2_pen * beta[1:]
        return float(nll), grad

    bounds = [*([(-30.0, 30.0)] * k), (-11.5, 9.2)]
    res = minimize(_obj, theta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 200, "ftol": 1e-9})
    if res.x is None or not np.all(np.isfinite(res.x)):
        return None, None
    beta_hat = res.x[:k]
    alpha_hat = float(math.exp(float(res.x[k])))
    if not np.all(np.abs(beta_hat) < 50.0) or not (1e-5 < alpha_hat < 1e4):
        return None, None
    return beta_hat, alpha_hat

def _fit_hurdle_count_stage(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    base_type: str,
    regularization_alpha: float | None = None,
    l1_wt: float = 0.0,
) -> tuple[dict[str, float], float | None, Any]:
    """
    Fits the zero-truncated count stage `P(Y = k | Y > 0, X)` (`k >= 1`) on positive rows
    using compiled Numba analytical gradients + L-BFGS-B (`_fit_ztnb2_fast` for `base_type="nbinom"`
    or `_fit_ztp_fast` for `base_type="poisson"`), with automatic fallback if positive observations
    are all `1` or if optimization encounters degenerate subsets.
    """
    zero_coefs = {str(f): 0.0 for f in feature_cols}
    y_all = train_df[target_col].to_numpy(dtype=np.float64, copy=False)
    pos_mask = y_all >= 1.0 - 1e-9
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return {"Intercept": -20.0, **zero_coefs}, None, None
    y_pos = np.ascontiguousarray(y_all[pos_mask], dtype=np.float64)
    if float(y_pos.max()) <= 1.0:
        return {"Intercept": -20.0, **zero_coefs}, None, None

    pos_df = train_df.loc[pos_mask]
    X, active_features = _build_design_matrix(pos_df, feature_cols)
    if n_pos <= len(active_features) + 2:
        X = np.ones((n_pos, 1), dtype=np.float64)
        active_features = []
    col_names = ["Intercept", *active_features]
    reg_a = float(regularization_alpha) if regularization_alpha is not None and regularization_alpha > 0.0 else 0.0

    # If L1 penalty is requested, use statsmodels fit_regularized on (y_pos, X)
    if reg_a > 0.0 and float(l1_wt) > 0.0:
        from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP, TruncatedLFPoisson

        try:
            dist_cls = TruncatedLFNegativeBinomialP if base_type == "nbinom" else TruncatedLFPoisson
            mod = dist_cls(y_pos, X)
            res = mod.fit_regularized(alpha=reg_a, L1_wt=float(l1_wt), maxiter=100, disp=False)
            params_arr = np.asarray(res.params, dtype=np.float64)
            if np.all(np.isfinite(params_arr)):
                beta_arr = params_arr[: len(col_names)]
                a_val = float(params_arr[-1]) if base_type == "nbinom" else None
                raw_params = {col_names[i]: float(beta_arr[i]) for i in range(len(col_names))}
                count_params = {
                    "Intercept": float(raw_params.get("Intercept", 0.0)),
                    **{str(f): float(raw_params.get(f, 0.0)) for f in feature_cols},
                }
                if a_val is not None and (not np.isfinite(a_val) or a_val <= 0.0 or a_val > 1e4):
                    a_val = None
                return count_params, a_val, None
        except Exception:
            pass

    reg_a_eff = reg_a
    ztp_beta = _fit_ztp_fast(y_pos, X, reg_alpha=reg_a_eff, l1_wt=l1_wt)
    # Guard against quasi-separation / collinearity slope explosion on small positive subsets:
    if len(active_features) > 0 and (
        ztp_beta is None
        or float(np.max(np.abs(ztp_beta[1:]))) > 5.0
        or (reg_a_eff == 0.0 and n_pos < 20 * len(active_features))
    ):
        reg_a_eff = max(reg_a_eff, 1e-2, 1.0 / max(float(n_pos), 1.0))
        ztp_beta = _fit_ztp_fast(y_pos, X, reg_alpha=reg_a_eff, l1_wt=0.0)
        if ztp_beta is not None and float(np.max(np.abs(ztp_beta[1:]))) > 5.0:
            ztp_beta = None

    beta_hat: np.ndarray | None = None
    alpha_val: float | None = None

    if base_type == "nbinom":
        beta_hat, alpha_val = _fit_ztnb2_fast(
            y_pos, X, reg_alpha=reg_a_eff, l1_wt=(l1_wt if reg_a_eff == reg_a else 0.0), init_beta=ztp_beta
        )
        if len(active_features) > 0 and (
            beta_hat is None or float(np.max(np.abs(beta_hat[1:]))) > 5.0
        ):
            reg_a_eff = max(reg_a_eff, 1e-2, 1.0 / max(float(n_pos), 1.0))
            if ztp_beta is None or float(np.max(np.abs(ztp_beta[1:]))) > 5.0:
                ztp_beta = _fit_ztp_fast(y_pos, X, reg_alpha=reg_a_eff, l1_wt=0.0)
            beta_hat, alpha_val = _fit_ztnb2_fast(
                y_pos, X, reg_alpha=reg_a_eff, l1_wt=0.0, init_beta=ztp_beta
            )
            if beta_hat is not None and float(np.max(np.abs(beta_hat[1:]))) > 5.0:
                beta_hat = None
        if beta_hat is None and active_features:
            X_int = np.ones((n_pos, 1), dtype=np.float64)
            b_int, a_int = _fit_ztnb2_fast(y_pos, X_int, reg_alpha=reg_a, l1_wt=l1_wt)
            if b_int is not None:
                return {"Intercept": float(b_int[0]), **zero_coefs}, a_int, None

    if beta_hat is None:
        beta_hat = ztp_beta
        alpha_val = None
        if beta_hat is None and active_features:
            X_int = np.ones((n_pos, 1), dtype=np.float64)
            b_int = _fit_ztp_fast(y_pos, X_int, reg_alpha=reg_a, l1_wt=l1_wt)
            if b_int is not None:
                return {"Intercept": float(b_int[0]), **zero_coefs}, None, None

    if beta_hat is None:
        mu_pos = max(float(y_pos.mean()) - 1.0, 1e-4)
        return {"Intercept": float(np.log(mu_pos)), **zero_coefs}, None, None

    raw_params = {col_names[i]: float(beta_hat[i]) for i in range(len(col_names))}
    count_params = {
        "Intercept": float(raw_params.get("Intercept", 0.0)),
        **{str(f): float(raw_params.get(f, 0.0)) for f in feature_cols},
    }
    return count_params, alpha_val, None

def _fit_standard_count_stage(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str,
    regularization_alpha: float | None = None,
    l1_wt: float = 0.0,
) -> tuple[dict[str, float], float | None, Any]:
    """
    Fits a standard (untruncated) Poisson (`model_type="poisson"`) or Negative Binomial NB2
    (`model_type="nbinom"`) GLM on all non-missing training rows (`y >= 0`) using compiled
    Numba analytical gradients + L-BFGS-B (`_fit_nb2_fast` or `_fit_poisson_fast`), honoring
    `sample_weight` if present on `train_df`, warm-starting NB2 from the fast Poisson solution,
    and falling back gracefully if L1 regularization is requested or if a subgroup is degenerate.
    """
    zero_coefs = {str(f): 0.0 for f in feature_cols}
    if len(train_df) == 0:
        return {"Intercept": -20.0, **zero_coefs}, None, None

    y_vec = np.ascontiguousarray(train_df[target_col].to_numpy(dtype=np.float64, copy=False))
    if float(y_vec.max()) <= 0.0:
        return {"Intercept": -20.0, **zero_coefs}, None, None

    w = (
        np.ascontiguousarray(train_df["sample_weight"].to_numpy(dtype=np.float64, copy=False))
        if "sample_weight" in train_df.columns
        else None
    )
    eff_n = float(w.sum()) if w is not None else float(len(train_df))

    n_pos = int((y_vec > 0.0).sum())
    X, active_features = _build_design_matrix(train_df, feature_cols)
    if n_pos <= len(active_features) + 1:
        X = np.ones((len(train_df), 1), dtype=np.float64)
        active_features = []
    col_names = ["Intercept", *active_features]
    reg_a = float(regularization_alpha) if regularization_alpha is not None and regularization_alpha > 0.0 else 0.0

    # If L1 penalty is requested, use statsmodels fit_regularized on (y_vec, X)
    if reg_a > 0.0 and float(l1_wt) > 0.0 and w is None:
        try:
            import statsmodels.api as sm

            mod = sm.NegativeBinomial(y_vec, X) if model_type == "nbinom" else sm.Poisson(y_vec, X)
            res = mod.fit_regularized(alpha=reg_a, L1_wt=float(l1_wt), maxiter=100, disp=False)
            params_arr = np.asarray(res.params, dtype=np.float64)
            if np.all(np.isfinite(params_arr)):
                k_cols = len(col_names)
                beta_arr = params_arr[:k_cols]
                a_val = float(params_arr[k_cols]) if (model_type == "nbinom" and len(params_arr) > k_cols) else None
                raw_params = {col_names[i]: float(beta_arr[i]) for i in range(k_cols)}
                coef_dict = {
                    "Intercept": float(raw_params.get("Intercept", 0.0)),
                    **{str(f): float(raw_params.get(f, 0.0)) for f in feature_cols},
                }
                if a_val is not None and (not np.isfinite(a_val) or a_val <= 0.0 or a_val > 1e4):
                    a_val = None
                return coef_dict, a_val, None
        except Exception:
            pass

    pois_beta = _fit_poisson_fast(y_vec, X, reg_alpha=reg_a, l1_wt=l1_wt, sample_weight=w)
    # Guard against collinearity / quasi-separation slope explosion on sparse count subsets
    # (e.g. log1p(rolling_mean_w) vs. zero_freq_w when positive counts are rare {0, 1} events):
    if reg_a == 0.0 and len(active_features) > 0:
        needs_ridge = (
            pois_beta is None
            or float(np.max(np.abs(pois_beta[1:]))) > 5.0
            or n_pos < 20 * len(active_features)
        )
        if needs_ridge:
            reg_a = max(1e-3, 1.0 / max(eff_n, 1.0))
            pois_beta = _fit_poisson_fast(y_vec, X, reg_alpha=reg_a, l1_wt=0.0, sample_weight=w)

    beta_hat: np.ndarray | None = None
    alpha_val: float | None = None

    if model_type == "nbinom":
        beta_hat, alpha_val = _fit_nb2_fast(
            y_vec, X, reg_alpha=reg_a, l1_wt=l1_wt, init_beta=pois_beta, sample_weight=w
        )
        if (
            reg_a == 0.0
            and len(active_features) > 0
            and (beta_hat is None or float(np.max(np.abs(beta_hat[1:]))) > 5.0)
        ):
            reg_a = max(1e-3, 1.0 / max(eff_n, 1.0))
            if pois_beta is None or float(np.max(np.abs(pois_beta[1:]))) > 5.0:
                pois_beta = _fit_poisson_fast(y_vec, X, reg_alpha=reg_a, l1_wt=0.0, sample_weight=w)
            beta_hat, alpha_val = _fit_nb2_fast(
                y_vec, X, reg_alpha=reg_a, l1_wt=0.0, init_beta=pois_beta, sample_weight=w
            )
        if beta_hat is None and active_features:
            X_int = np.ones((len(train_df), 1), dtype=np.float64)
            b_int, a_int = _fit_nb2_fast(y_vec, X_int, reg_alpha=reg_a, l1_wt=l1_wt, sample_weight=w)
            if b_int is not None:
                return {"Intercept": float(b_int[0]), **zero_coefs}, a_int, None

    if beta_hat is None:
        beta_hat = pois_beta
        alpha_val = None
        if beta_hat is None and active_features:
            X_int = np.ones((len(train_df), 1), dtype=np.float64)
            b_int = _fit_poisson_fast(y_vec, X_int, reg_alpha=reg_a, l1_wt=l1_wt, sample_weight=w)
            if b_int is not None:
                return {"Intercept": float(b_int[0]), **zero_coefs}, None, None

    if beta_hat is None:
        mu_mean = float(np.dot(w, y_vec)) / max(eff_n, 1e-12) if w is not None else float(y_vec.mean())
        mu_bar = max(mu_mean, 1e-6)
        return {"Intercept": float(np.log(mu_bar)), **zero_coefs}, None, None

    raw_params = {col_names[i]: float(beta_hat[i]) for i in range(len(col_names))}
    coef_dict = {
        "Intercept": float(raw_params.get("Intercept", 0.0)),
        **{str(f): float(raw_params.get(f, 0.0)) for f in feature_cols},
    }
    return coef_dict, alpha_val, None

def train_single_glm(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_type: str = "nbinom",
    regularization_alpha: float | None = None,
    l1_wt: float = 0.0,
    hurdle: bool = False,
) -> tuple[dict[str, Any], Any]:
    """
    Trains a single log-link Poisson or Negative Binomial GLM (standard or zero-hurdle)
    for one group and one horizon.

    What it does
    ------------
    1. Filters `df` to training rows (`is_test == 0`) where `target_col` is not `NaN`.
    2. **Standard GLM (`hurdle=False`, `model_type in ("nbinom", "poisson")`)**:
       Builds the numeric design matrix `X` (`Intercept` + active features) directly and fits
       standard Negative Binomial NB2 (`_fit_nb2_fast`) or Poisson (`_fit_poisson_fast`) via
       compiled Numba analytical gradients + L-BFGS-B.
    3. **Zero-Hurdle GLM (`hurdle=True` or `model_type in ("hurdle_nbinom", "hurdle_poisson")`)**:
       Fits a two-part hurdle model using compiled Numba analytical gradients + L-BFGS-B:
       - *Binary hurdle stage*: logistic regression (`_fit_logit_fast`) on `1{target_col > 0}`
         across all training rows, producing `"hurdle_coefficients"`.
       - *Zero-truncated count stage*: Zero-Truncated NB2 (`"hurdle_nbinom"`, `_fit_ztnb2_fast`)
         or Zero-Truncated Poisson (`"hurdle_poisson"`, `_fit_ztp_fast`) fitted strictly on positive
         training rows (`target_col > 0`), producing `"coefficients"` and `"alpha"`.
    4. Separates the Negative Binomial dispersion parameter `"alpha"` from the regression
       `"coefficients"` dictionary so `"coefficients"` strictly maps `"Intercept"` and
       covariate names to their linear weights.

    Where it is used
    ----------------
    Called by `GLMForecaster.fit` and `time_series.train_glm`.
    """
    if hurdle and model_type in ("nbinom", "poisson"):
        model_type = f"hurdle_{model_type}"

    train_df = df[~df[target_col].isna()]
    if "is_test" in train_df.columns:
        train_df = train_df[train_df["is_test"] == 0]

    if model_type in ("hurdle_nbinom", "hurdle_poisson"):
        base_type = "nbinom" if model_type == "hurdle_nbinom" else "poisson"
        hurdle_params, hurdle_summary = _fit_hurdle_binary_stage(
            train_df,
            feature_cols,
            target_col,
            regularization_alpha=regularization_alpha,
            l1_wt=l1_wt,
        )
        count_params, alpha_val, count_summary = _fit_hurdle_count_stage(
            train_df,
            feature_cols,
            target_col,
            base_type=base_type,
            regularization_alpha=regularization_alpha,
            l1_wt=l1_wt,
        )
        prod_model = {
            "model_type": model_type,
            "horizon": target_col,
            "coefficients": count_params,
            "hurdle_coefficients": hurdle_params,
            "alpha": float(alpha_val) if alpha_val is not None and np.isfinite(alpha_val) else None,
        }
        return prod_model, count_summary if count_summary is not None else hurdle_summary

    if model_type not in ("nbinom", "poisson"):
        raise ValueError(
            f"Unsupported distribution: '{model_type}'. Supported options are "
            "'nbinom', 'poisson', 'hurdle_nbinom', 'hurdle_poisson'."
        )

    coef_dict, alpha_val, summary = _fit_standard_count_stage(
        train_df,
        feature_cols,
        target_col,
        model_type=model_type,
        regularization_alpha=regularization_alpha,
        l1_wt=l1_wt,
    )
    prod_model = {
        "model_type": model_type,
        "horizon": target_col,
        "coefficients": coef_dict,
        "alpha": float(alpha_val) if alpha_val is not None and np.isfinite(alpha_val) else None,
    }
    return prod_model, summary
