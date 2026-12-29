"""High-level DDLTCalculator orchestrator."""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from numba.typed import List as NumbaList

from opti_stock.ddlt.convolution import (
    DEFAULT_SUPPORT_TOL,
    DEFAULT_TAIL_TOL,
    support_tol_for_service_level,
)
from opti_stock.ddlt.pmf_kernels import (
    _ddlt_from_glm_batch_numba,
    _ddlt_from_quantiles_batch_numba,
)
from opti_stock.ddlt.quantiles_kernels import _pmf_quantiles_numba
from opti_stock.distributions.discrete import DiscreteDistribution

logger = logging.getLogger(__name__)


class DDLTCalculator:
    """
    Model-agnostic Demand-During-Lead-Time (DDLT) calculator.

    What it does
    ------------
    Combines multi-horizon per-period demand forecasts in a DataFrame (represented either as
    predicted quantile columns ``target_t_plus_<h>_q<tau>`` or as GLM ``(mu, alpha)`` columns
    ``target_t_plus_<h>_mu`` / ``target_t_plus_<h>_alpha``) with a replenishment lead-time
    distribution ``L`` and review period ``R = cycle_time`` (measured in forecast periods).

    Depending on ``return_distribution``:
    - ``return_distribution=True``: attaches a ``demand_distribution`` column containing a
      :class:`DiscreteDistribution` object per row (used by budgeted newsvendor, calibration
      evaluation, or downstream simulation).
    - ``return_distribution=False``: directly evaluates the ``service_level`` quantile of each
      row's DDLT distribution in ``O(1)`` extra memory and attaches an integer ``target_inventory``
      column (without allocating :class:`DiscreteDistribution` objects).

    Why it is needed
    ----------------
    Decouples uncertainty propagation (convolving per-period forecasts across random lead times,
    handling fallback distributions when ``max(L + R) > H``, and tightening support truncation
    for high service levels) from the specific forecasting model family.

    Where it is used
    ----------------
    - :meth:`GLMForecaster.compute_ddlt` (calls :meth:`from_glm_group`)
    - :meth:`CatBoostQuantileForecaster.compute_ddlt` (calls :meth:`from_quantiles_group`)
    - :meth:`XGBoostQuantileForecaster.compute_ddlt` (calls :meth:`from_quantiles_group`)
    - :meth:`EmpiricalQuantileForecaster.compute_ddlt` (calls :meth:`from_quantiles_group`)
    - :meth:`DiscreteTimeSeries.compute_lead_time_demand_glm` and
      :meth:`DiscreteTimeSeries.compute_lead_time_demand_catboost`
    """

    def __init__(
        self,
        lead_time: DiscreteDistribution | dict[Any, DiscreteDistribution],
        cycle_time: int = 0,
        lead_time_keys: list[str] | None = None,
        tol: float = DEFAULT_SUPPORT_TOL,
        tail_tol: float = DEFAULT_TAIL_TOL,
        max_service_level: float | None = None,
    ):
        if cycle_time < 0:
            raise ValueError("'cycle_time' must be non-negative.")
        if max_service_level is not None and not (0.0 <= float(max_service_level) <= 1.0):
            raise ValueError("'max_service_level' must be between 0 and 1.")
        self.lead_time = lead_time
        self.cycle_time = cycle_time
        self.lead_time_keys = list(lead_time_keys) if lead_time_keys else []
        self.tol = tol
        self.tail_tol = tail_tol
        self.max_service_level = max_service_level

    def effective_tol(self, n_terms: int, service_levels: np.ndarray | None = None) -> float:
        """
        Compute the per-period upper-tail support tolerance ``tol`` that keeps DDLT quantiles
        accurate up to the highest requested service level across ``n_terms = max(L + R)`` periods.

        Uses the maximum of ``self.max_service_level`` and any finite values in ``service_levels``,
        then delegates to :func:`support_tol_for_service_level`. Never loosens ``self.tol``.
        """
        candidates = []
        if self.max_service_level is not None:
            candidates.append(float(self.max_service_level))
        if service_levels is not None and len(service_levels) > 0:
            finite = service_levels[np.isfinite(service_levels)]
            if len(finite) > 0:
                candidates.append(float(np.max(finite)))
        if not candidates:
            return float(self.tol)
        return support_tol_for_service_level(max(candidates), n_terms=n_terms, base_tol=float(self.tol))

    def _shifted_lead_time(self, lt: DiscreteDistribution) -> DiscreteDistribution:
        """
        Return a copy of the lead-time distribution ``L`` shifted by ``self.cycle_time`` (``R``)
        and split to unit bin width (`bin_size = 1`), representing the total protection window ``L + R``.
        """
        lt_with_cycle = lt.copy()
        lt_with_cycle.shift(self.cycle_time)
        if lt_with_cycle.min < 0:
            raise ValueError("Lead time plus cycle time must have non-negative support.")
        if lt_with_cycle.bin_size != 1:
            lt_with_cycle.split_bins()
        return lt_with_cycle

    @staticmethod
    def _build_default_demand(
        row: pd.Series, max_lt: int, horizon: int, tol: float = DEFAULT_SUPPORT_TOL
    ) -> DiscreteDistribution | None:
        """
        Construct a series' historical best-fit parametric distribution from row columns
        ``(best_fit, distr_param_0, distr_param_1, distr_param_2)`` when ``max_lt > horizon``.
        """
        if max_lt <= horizon:
            return None
        best_fit = row.get("best_fit")
        if pd.isna(best_fit) or best_fit is None:
            raise ValueError(
                f"Lead time + cycle time ({max_lt}) exceeds forecast horizon ({horizon}), "
                "and no fallback 'best_fit' distribution is present."
            )
        params = tuple(
            row[c]
            for c in ("distr_param_0", "distr_param_1", "distr_param_2")
            if c in row and not pd.isna(row[c])
        )
        return DiscreteDistribution.from_parametric(str(best_fit), params, tol=tol)

    def _default_demand_arrays(
        self, gdf: pd.DataFrame, max_lt: int, horizon: int, tol: float
    ) -> list[tuple[np.ndarray, int]]:
        """
        Build per-row ``(pmf, min)`` tuples of the historical best-fit fallback distribution
        used for days ``h >= horizon`` when ``max(L + R) > horizon``.

        Why it is needed
        ----------------
        When a prediction DataFrame has multiple test days per series (e.g. 28 test days x 3,049
        items = 85,372 rows), the fallback parameters ``(best_fit, distr_param_0..2)`` are static
        per series. Caching by ``(best_fit, params)`` tuple builds only 3,049 distributions
        instead of 85,372 and avoids slow ``DataFrame.iloc`` row slicing.
        """
        cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
        present = [c for c in cols if c in gdf.columns]
        values = gdf[present].to_numpy(dtype=object)
        cache: dict[tuple, tuple[np.ndarray, int]] = {}
        out: list[tuple[np.ndarray, int]] = []
        for row in values:
            key = tuple(None if pd.isna(v) else v for v in row)
            hit = cache.get(key)
            if hit is None:
                distr = self._build_default_demand(pd.Series(row, index=present), max_lt, horizon, tol=tol)
                hit = (np.ascontiguousarray(distr.pmf, dtype=np.float64), int(distr.min))
                cache[key] = hit
            out.append(hit)
        return out

    def _default_demand_packed(
        self, gdf: pd.DataFrame, max_lt: int, horizon: int, tol: float, needs_default: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Pack unique per-series fallback distributions into flat contiguous Numba arrays
        ``(default_pmf_flat, default_offsets, default_mins, row_default_idx)`` for ``prange`` batch kernels.
        """
        n_rows = len(gdf)
        if not needs_default or n_rows == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.full(n_rows, -1, dtype=np.int64),
            )
        cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
        present = [c for c in cols if c in gdf.columns]
        values = gdf[present].to_numpy(dtype=object)
        cache_idx: dict[tuple, int] = {}
        unique_pmfs: list[np.ndarray] = []
        unique_mins: list[int] = []
        row_default_idx = np.empty(n_rows, dtype=np.int64)
        for i, row in enumerate(values):
            key = tuple(None if pd.isna(v) else v for v in row)
            idx = cache_idx.get(key)
            if idx is None:
                distr = self._build_default_demand(pd.Series(row, index=present), max_lt, horizon, tol=tol)
                idx = len(unique_pmfs)
                unique_pmfs.append(np.ascontiguousarray(distr.pmf, dtype=np.float64))
                unique_mins.append(int(distr.min))
                cache_idx[key] = idx
            row_default_idx[i] = idx

        lengths = np.fromiter((len(p) for p in unique_pmfs), dtype=np.int64, count=len(unique_pmfs))
        default_offsets = np.zeros(len(unique_pmfs) + 1, dtype=np.int64)
        np.cumsum(lengths, out=default_offsets[1:])
        default_pmf_flat = (
            np.ascontiguousarray(np.concatenate(unique_pmfs), dtype=np.float64)
            if unique_pmfs
            else np.empty(0, dtype=np.float64)
        )
        default_mins = np.asarray(unique_mins, dtype=np.int64)
        return default_pmf_flat, default_offsets, default_mins, row_default_idx

    def from_quantiles_group(
        self,
        gdf: pd.DataFrame,
        lead_time: DiscreteDistribution,
        target_cols: list[str],
        quantiles: tuple[float, ...] | list[float] | np.ndarray,
        return_distribution: bool = False,
        pred_first_period: bool = True,
        period_col: str = "day",
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        Compute DDLT distributions or ``target_inventory`` from multi-horizon quantile columns
        (``target_t_plus_<h>_q<tau>``) for a group of rows sharing a single ``lead_time`` distribution.

        What it does
        ------------
        1. Optionally filters ``gdf`` to the first decision period if ``pred_first_period=True``
           (`pred_first_day` is accepted as a backward-compatible keyword alias).
        2. Reshapes all ``horizon * len(quantiles)`` predicted quantile columns into a contiguous
           3D float64 tensor ``q_matrix`` of shape ``(n_rows, horizon, num_quantiles)``.
        3. Computes the effective support truncation tolerance ``tol_eff`` and prepares fallback
           distributions if ``max(L + R) > horizon``.
        4. Calls the multi-core parallel :func:`_ddlt_from_quantiles_batch_numba` kernel across
           all rows and attaches either ``demand_distribution`` (:class:`DiscreteDistribution`)
           or ``target_inventory`` (`int`).
        """
        from opti_stock.distributions.quantile import validate_quantile_levels
        from opti_stock.models.contracts import quantile_col_name

        t0 = time.perf_counter()
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        if eff_first:
            first_period = gdf[period_col].min()
            gdf = gdf[gdf[period_col] == first_period].copy()
        else:
            gdf = gdf.copy()

        levels = validate_quantile_levels(quantiles)
        horizon = len(target_cols)
        if horizon == 0:
            raise ValueError("At least one forecast horizon is required.")

        if not return_distribution:
            service_levels_arr = np.ascontiguousarray(gdf["service_level"].to_numpy(dtype=np.float64))
            if np.any((service_levels_arr < 0) | (service_levels_arr > 1)):
                raise ValueError("'service_levels' values must be between 0 and 1.")
        else:
            service_levels_arr = np.empty(0, dtype=np.float64)

        q_cols = [quantile_col_name(t, q) for t in target_cols for q in levels]
        missing_cols = [c for c in q_cols if c not in gdf.columns]
        if missing_cols:
            raise ValueError(f"Missing columns required to compute target inventory: {missing_cols}.")

        lt_with_cycle = self._shifted_lead_time(lead_time)
        lt_pmf = np.ascontiguousarray(lt_with_cycle.pmf, dtype=np.float64)
        lt_min = int(lt_with_cycle.min)
        needs_default = lt_with_cycle.max > horizon
        if needs_default:
            param_cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
            missing_param = [c for c in param_cols if c not in gdf.columns]
            if missing_param:
                raise ValueError(f"Missing columns required to compute target inventory: {missing_param}.")

        n_terms = max(int(lt_with_cycle.max), 1)
        tol_eff = self.effective_tol(n_terms, None if return_distribution else service_levels_arr)
        logger.info(
            "Computing Numba DDLT from quantiles for %d rows (horizon=%d, quantiles=%d, L+R support=[%d, %d], tol=%.1e)...",
            len(gdf),
            horizon,
            len(levels),
            lt_with_cycle.min,
            lt_with_cycle.max,
            tol_eff,
        )

        num_q = len(levels)
        q_matrix = np.ascontiguousarray(
            gdf[q_cols].to_numpy(dtype=np.float64).reshape(len(gdf), horizon, num_q)
        )
        bad_q = ~np.isfinite(q_matrix)
        if np.any(bad_q):
            row_num = int(np.argmax(bad_q.any(axis=(1, 2))))
            raise ValueError(f"Invalid quantile forecast for row {row_num}: {q_matrix[row_num]}.")

        default_pmf_flat, default_offsets, default_mins, row_default_idx = self._default_demand_packed(
            gdf, int(lt_with_cycle.max), horizon, tol_eff, needs_default
        )
        pmf_flat, offsets, mins, targets = _ddlt_from_quantiles_batch_numba(
            lt_pmf,
            lt_min,
            levels,
            q_matrix,
            default_pmf_flat,
            default_offsets,
            default_mins,
            row_default_idx,
            service_levels_arr,
            return_distribution,
            tol_eff,
            self.tail_tol,
        )

        if return_distribution:
            trunc_tol = n_terms * tol_eff
            gdf["demand_distribution"] = [
                DiscreteDistribution._from_normalized(
                    pmf_flat[offsets[i] : offsets[i + 1]], int(mins[i]), 1, truncation_tol=trunc_tol
                )
                for i in range(len(gdf))
            ]
        else:
            gdf["target_inventory"] = targets
        logger.info("DDLT from quantiles completed for %d rows in %.2fs", len(gdf), time.perf_counter() - t0)
        return gdf

    def from_glm_group(
        self,
        gdf: pd.DataFrame,
        lead_time: DiscreteDistribution,
        target_cols: list[str],
        glm_mu_cols: list[str] | None = None,
        glm_alpha_cols: list[str] | None = None,
        return_distribution: bool = False,
        pred_first_period: bool = True,
        period_col: str = "day",
        glm_pi_cols: list[str] | None = None,
        glm_lambda_cols: list[str] | None = None,
        *,
        pred_first_day: bool | None = None,
        use_hurdle: bool | None = None,
    ) -> pd.DataFrame:
        """
        Compute DDLT distributions or ``target_inventory`` from GLM parameter columns
        (standard ``(mu, alpha)`` or hurdle ``(pi, lambda, alpha)``) for a group of rows
        sharing a single ``lead_time`` distribution.

        What it does
        ------------
        1. Extracts contiguous 2D arrays ``mu_arr`` and ``alpha_arr`` (plus ``pi_arr`` and
           ``lam_arr`` when hurdle columns ``<target>_pi`` and ``<target>_lambda`` are present)
           of shape ``(n_rows, horizon)``.
        2. Computes the effective truncation tolerance ``tol_eff`` and caches any historical
           fallback distributions needed when ``max(L + R) > horizon``.
        3. Calls the multi-core parallel :func:`_ddlt_from_glm_batch_numba` kernel across
           all rows and attaches either ``demand_distribution`` or ``target_inventory``.
        """
        t0 = time.perf_counter()
        eff_first = pred_first_period if pred_first_day is None else bool(pred_first_day)
        if eff_first:
            first_period = gdf[period_col].min()
            gdf = gdf[gdf[period_col] == first_period].copy()
        else:
            gdf = gdf.copy()

        if glm_mu_cols is None:
            glm_mu_cols = [f"{col_name}_mu" for col_name in target_cols]
        if glm_alpha_cols is None:
            glm_alpha_cols = [f"{col_name}_alpha" for col_name in target_cols]
        horizon = len(glm_mu_cols)
        if horizon != len(glm_alpha_cols):
            raise ValueError("Number of 'mu' and 'alpha' columns do not match.")
        if horizon == 0:
            raise ValueError("At least one GLM forecast horizon is required.")

        default_pi_cols = [f"{col_name}_pi" for col_name in target_cols]
        default_lam_cols = [f"{col_name}_lambda" for col_name in target_cols]
        if use_hurdle is None:
            has_explicit_hurdle = glm_pi_cols is not None and glm_lambda_cols is not None
            has_default_hurdle = all(c in gdf.columns for c in default_pi_cols + default_lam_cols) and (
                len(gdf) == 0 or not bool(gdf[default_lam_cols].isna().all().all())
            )
            eff_hurdle = has_explicit_hurdle or has_default_hurdle
        else:
            eff_hurdle = bool(use_hurdle)
        use_hurdle = eff_hurdle
        if use_hurdle:
            if glm_pi_cols is None:
                glm_pi_cols = default_pi_cols
            if glm_lambda_cols is None:
                glm_lambda_cols = default_lam_cols
            if len(glm_pi_cols) != horizon or len(glm_lambda_cols) != horizon:
                raise ValueError("Number of 'pi', 'lambda', and 'mu' columns do not match.")

        if not return_distribution:
            service_levels_arr = np.ascontiguousarray(gdf["service_level"].to_numpy(dtype=np.float64))
            if np.any((service_levels_arr < 0) | (service_levels_arr > 1)):
                raise ValueError("'service_levels' values must be between 0 and 1.")
        else:
            service_levels_arr = np.empty(0, dtype=np.float64)

        lt_with_cycle = self._shifted_lead_time(lead_time)
        needs_default = lt_with_cycle.max > horizon
        param_cols = ["best_fit", "distr_param_0", "distr_param_1", "distr_param_2"]
        hurdle_req = (glm_pi_cols + glm_lambda_cols) if use_hurdle else []
        required_cols = glm_mu_cols + glm_alpha_cols + hurdle_req + (param_cols if needs_default else [])
        missing_cols = [col for col in required_cols if col not in gdf.columns]
        if missing_cols:
            raise ValueError(f"Missing columns required to compute target inventory: {missing_cols}.")

        n_terms = max(int(lt_with_cycle.max), 1)
        tol_eff = self.effective_tol(n_terms, None if return_distribution else service_levels_arr)
        logger.info(
            "Computing DDLT from %sGLM parameters for %d rows (horizon=%d, L+R support=[%d, %d], tol=%.1e)...",
            "hurdle " if use_hurdle else "",
            len(gdf),
            horizon,
            lt_with_cycle.min,
            lt_with_cycle.max,
            tol_eff,
        )

        mu_arr = np.ascontiguousarray(gdf[glm_mu_cols].to_numpy(dtype=np.float64))
        alpha_arr = np.ascontiguousarray(gdf[glm_alpha_cols].to_numpy(dtype=np.float64))
        bad = ~np.isfinite(mu_arr) | (mu_arr < 0)
        if np.any(bad):
            row_num = int(np.argmax(bad.any(axis=1)))
            raise ValueError(f"Invalid GLM mean for row {row_num}: {mu_arr[row_num]}.")

        if use_hurdle:
            pi_arr = np.ascontiguousarray(gdf[glm_pi_cols].to_numpy(dtype=np.float64))
            lam_arr = np.ascontiguousarray(gdf[glm_lambda_cols].to_numpy(dtype=np.float64))
            bad_h = (~np.isnan(pi_arr) & ((pi_arr < 0.0) | (pi_arr > 1.0))) | ~np.isfinite(lam_arr) | (lam_arr < 0.0)
            if np.any(bad_h):
                row_num = int(np.argmax(bad_h.any(axis=1)))
                raise ValueError(
                    f"Invalid hurdle GLM parameters for row {row_num}: pi={pi_arr[row_num]}, lambda={lam_arr[row_num]}."
                )
        else:
            pi_arr = np.empty((0, 0), dtype=np.float64)
            lam_arr = np.empty((0, 0), dtype=np.float64)

        lt_pmf = np.ascontiguousarray(lt_with_cycle.pmf, dtype=np.float64)
        lt_min = int(lt_with_cycle.min)
        default_pmf_flat, default_offsets, default_mins, row_default_idx = self._default_demand_packed(
            gdf, int(lt_with_cycle.max), horizon, tol_eff, needs_default
        )

        pmf_flat, offsets, mins, targets = _ddlt_from_glm_batch_numba(
            lt_pmf,
            lt_min,
            mu_arr,
            alpha_arr,
            pi_arr,
            lam_arr,
            use_hurdle,
            default_pmf_flat,
            default_offsets,
            default_mins,
            row_default_idx,
            service_levels_arr,
            return_distribution,
            tol_eff,
            self.tail_tol,
        )

        if return_distribution:
            trunc_tol = n_terms * tol_eff
            gdf["demand_distribution"] = [
                DiscreteDistribution._from_normalized(
                    pmf_flat[offsets[i] : offsets[i + 1]], int(mins[i]), 1, truncation_tol=trunc_tol
                )
                for i in range(len(gdf))
            ]
        else:
            gdf["target_inventory"] = targets
        logger.info("DDLT from GLM completed for %d rows in %.2fs", len(gdf), time.perf_counter() - t0)
        return gdf

    def from_schema_group(
        self,
        gdf: pd.DataFrame,
        lead_time: DiscreteDistribution,
        schema: Any = None,
        return_distribution: bool = False,
        pred_first_period: bool = True,
        period_col: str = "day",
        *,
        pred_first_day: bool | None = None,
    ) -> pd.DataFrame:
        """
        Compute DDLT distributions or ``target_inventory`` by dispatching automatically on
        a typed :class:`~opti_stock.models.contracts.ForecastSchema` (or the schema
        attached to ``gdf.attrs['forecast_schema']``).
        """
        from opti_stock.models.contracts import ForecastRepresentation, ForecastSchema

        resolved = (
            schema
            if isinstance(schema, ForecastSchema)
            else ForecastSchema.from_dataframe(gdf)
        )
        if not resolved.supports_ddlt:
            raise TypeError(
                f"Cannot compute DDLT from ForecastSchema with representation={resolved.representation!r} "
                f"(forecaster_type={resolved.forecaster_type!r}); point forecasts predict conditional means only."
            )
        if resolved.representation == ForecastRepresentation.QUANTILES.value:
            return self.from_quantiles_group(
                gdf,
                lead_time,
                list(resolved.target_cols),
                resolved.quantiles,
                return_distribution=return_distribution,
                pred_first_period=pred_first_period,
                period_col=period_col,
                pred_first_day=pred_first_day,
            )
        if resolved.is_parametric:
            return self.from_glm_group(
                gdf,
                lead_time,
                list(resolved.target_cols),
                glm_mu_cols=resolved.mean_cols(),
                glm_alpha_cols=resolved.alpha_cols(),
                return_distribution=return_distribution,
                pred_first_period=pred_first_period,
                period_col=period_col,
                glm_pi_cols=resolved.pi_cols() if resolved.is_hurdle else None,
                glm_lambda_cols=resolved.lambda_cols() if resolved.is_hurdle else None,
                pred_first_day=pred_first_day,
            )
        raise ValueError(
            f"DDLTCalculator.from_schema_group requires a homogeneous parametric or quantile schema; "
            f"for hybrid schemas ({resolved.representation!r}), call the router's compute_ddlt()."
        )
